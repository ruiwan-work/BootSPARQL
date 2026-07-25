#!/usr/bin/env python3
"""Generate question-SPARQL pairs for endpoint datasets.

The generator expands an endpoint subgraph around entities from the local RDF
cache, uses imported question-SPARQL pairs as few-shot examples, asks an LLM via
OpenRouter for a new pair, and validates the generated SPARQL against the live
endpoint.

Normal runs contact both OpenRouter and live SPARQL endpoints. Use ``--dry-run``
to build one prompt without network calls or output files.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import signal
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    print("Install PyYAML: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

try:
    from rdflib import BNode, Graph, URIRef
except ImportError:
    print("Install rdflib: pip install rdflib", file=sys.stderr)
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from generate_questions import (
    DEFAULT_MODEL,
    OPENROUTER_API_KEY_ENV,
    call_openrouter,
    load_dataset_config,
    load_kg,
    normalize_question_entry,
    parse_single_question,
    resolve_dataset_dir,
    subgraph_to_turtle,
)
from import_examples import infer_used_terms, service_endpoints, sparql_features


ROOT = Path(__file__).resolve().parent
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

HTTP_IRI_RE = re.compile(r"^https?://[^\s<>{}|^`\"\\]+$")

RDF_FORMATS_BY_SUFFIX = {
    ".ttl": "turtle",
    ".nt": "nt",
    ".n3": "n3",
    ".rdf": "xml",
    ".owl": "xml",
    ".xml": "xml",
    ".jsonld": "json-ld",
}


def load_env_value(path: Path, key: str) -> None:
    """Load one env var from a simple .env file if it is not already set."""
    if os.environ.get(key) or not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ[key] = value
        return


load_env_value(ROOT / ".env", OPENROUTER_API_KEY_ENV)

ENDPOINT_SYSTEM_PROMPT = """You are an expert in Semantic Web question generation and SPARQL. Your task is to write one new natural language question and its corresponding SPARQL query for a remote SPARQL endpoint.

Use the fresh endpoint subgraph as grounding context and the imported examples as style/schema guidance. Output only valid YAML for one question block; do not wrap it in markdown code fences or add explanation."""

JUDGE_SYSTEM_PROMPT = """You are an expert Semantic Web evaluator.
Judge whether a generated natural-language question and SPARQL query form a useful,
answerable, and well-aligned question-query pair for the target endpoint.
Return only compact JSON."""


class EndpointQueryError(RuntimeError):
    """Raised when a live endpoint query fails."""


def format_for_path(path: Path) -> str:
    return RDF_FORMATS_BY_SUFFIX.get(path.suffix.lower(), "turtle")


def safe_sparql_iri(value: str) -> str | None:
    value = value.strip()
    if not HTTP_IRI_RE.match(value):
        return None
    return f"<{value}>"


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return []
    raw = data.get("questions")
    if isinstance(raw, list):
        return [q for q in raw if isinstance(q, dict)]
    if isinstance(raw, dict):
        return [raw]
    return []


def extract_sparql(entry: dict) -> str:
    query = entry.get("query")
    if isinstance(query, dict):
        return str(query.get("sparql") or "").strip()
    if isinstance(query, str):
        return query.strip()
    return str(entry.get("sparql") or "").strip()


def extract_question_text(entry: dict) -> str:
    question = entry.get("question")
    if isinstance(question, dict):
        return str(question.get("en") or "").strip()
    if isinstance(question, str):
        return question.strip()
    return ""


def entry_endpoint_values(entry: dict) -> list[str]:
    values: list[str] = []
    raw = entry.get("endpoints")
    if isinstance(raw, list):
        values.extend(str(v).strip() for v in raw if str(v).strip())
    raw_endpoint = entry.get("endpoint")
    if isinstance(raw_endpoint, str):
        values.extend(part.strip() for part in raw_endpoint.split(";") if part.strip())
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def endpoint_match_key(endpoint: str) -> str:
    return endpoint.strip().rstrip("/")


def same_endpoint(left: str, right: str) -> bool:
    return endpoint_match_key(left) == endpoint_match_key(right)


def filter_entries_by_endpoint(pool: list[dict], endpoint: str) -> list[dict]:
    return [
        entry for entry in pool
        if any(same_endpoint(value, endpoint) for value in entry_endpoint_values(entry))
    ]


def unique_entry_endpoints(pool: list[dict]) -> list[str]:
    by_key: dict[str, str] = {}
    for entry in pool:
        for endpoint in entry_endpoint_values(entry):
            key = endpoint_match_key(endpoint)
            if key and key not in by_key:
                by_key[key] = endpoint
    return list(by_key.values())


def configured_dataset_endpoint(cfg: dict) -> str:
    endpoint_cfg = cfg.get("endpoint")
    if isinstance(endpoint_cfg, dict) and endpoint_cfg.get("url"):
        return str(endpoint_cfg["url"]).strip()
    return ""


def first_query_keyword(sparql: str) -> str:
    for raw_line in sparql.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        word = line.split(None, 1)[0].upper()
        if word in {"PREFIX", "BASE"}:
            continue
        return word
    return ""


def ensure_select_limit(sparql: str, limit: int) -> str:
    if first_query_keyword(sparql) != "SELECT":
        return sparql
    if re.search(r"\bLIMIT\s+\d+\b", sparql, flags=re.I):
        return sparql
    return sparql.rstrip().rstrip(";") + f"\nLIMIT {limit}\n"


def endpoint_values(entry: dict, cfg: dict) -> list[str]:
    values = entry_endpoint_values(entry)
    configured = configured_dataset_endpoint(cfg)
    if configured:
        values.append(configured)
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def endpoint_candidates(endpoint: str) -> list[str]:
    candidates = [endpoint]
    if endpoint.endswith("/"):
        candidates.append(endpoint.rstrip("/"))
    else:
        candidates.append(endpoint + "/")
    out: list[str] = []
    for candidate in candidates:
        if candidate not in out:
            out.append(candidate)
    return out


def request_endpoint_json(endpoint: str, sparql: str, timeout: int, method: str) -> dict:
    encoded = urllib.parse.urlencode({"query": sparql, "format": "json"})
    headers = {
        "Accept": "application/sparql-results+json, application/json;q=0.9, */*;q=0.1",
        "User-Agent": "BootSPARQL/endpoint-generator",
    }
    if method == "GET":
        separator = "&" if "?" in endpoint else "?"
        req = urllib.request.Request(f"{endpoint}{separator}{encoded}", headers=headers, method="GET")
    else:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(endpoint, data=encoded.encode("utf-8"), headers=headers, method="POST")

    with endpoint_request_deadline(timeout):
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                ctype = resp.headers.get("content-type", "unknown content type")
                raise EndpointQueryError(f"Endpoint returned non-JSON response ({ctype})") from exc


def query_endpoint_json(endpoint: str, sparql: str, timeout: int) -> tuple[dict, str]:
    errors: list[str] = []
    for candidate in endpoint_candidates(endpoint):
        for method in ("POST", "GET"):
            try:
                return request_endpoint_json(candidate, sparql, timeout, method), candidate
            except urllib.error.HTTPError as exc:
                errors.append(f"{method} {candidate}: HTTP {exc.code}")
                if exc.code == 404 and candidate.endswith("/"):
                    break
            except Exception as exc:
                errors.append(f"{method} {candidate}: {exc}")
    detail = "; ".join(errors[-4:]) if errors else "endpoint query failed"
    raise EndpointQueryError(detail)


@contextlib.contextmanager
def endpoint_request_deadline(timeout: int):
    """Wall-clock deadline for endpoint calls that ignore socket timeouts."""
    if (
        timeout <= 0
        or not hasattr(signal, "setitimer")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def raise_timeout(signum, frame):  # noqa: ARG001 - signal handler signature.
        raise TimeoutError(f"endpoint request exceeded {timeout} seconds")

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def request_endpoint_rdf(endpoint: str, sparql: str, timeout: int, method: str) -> tuple[bytes, str]:
    encoded = urllib.parse.urlencode({"query": sparql, "format": "text/turtle"})
    headers = {
        "Accept": "text/turtle, application/rdf+xml;q=0.8, application/n-triples;q=0.7, */*;q=0.1",
        "User-Agent": "BootSPARQL/endpoint-generator",
    }
    if method == "GET":
        separator = "&" if "?" in endpoint else "?"
        req = urllib.request.Request(f"{endpoint}{separator}{encoded}", headers=headers, method="GET")
    else:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(endpoint, data=encoded.encode("utf-8"), headers=headers, method="POST")

    with endpoint_request_deadline(timeout):
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), resp.headers.get("content-type", "")


def parse_rdf_response(raw: bytes, content_type: str) -> Graph:
    text = raw.decode("utf-8", errors="replace")
    ctype = content_type.lower()
    preferred: list[str] = []
    if "turtle" in ctype or "ttl" in ctype:
        preferred.append("turtle")
    if "rdf+xml" in ctype or "application/xml" in ctype or "text/xml" in ctype:
        preferred.append("xml")
    if "n-triples" in ctype:
        preferred.append("nt")
    if "ld+json" in ctype:
        preferred.append("json-ld")

    for fmt in preferred + ["turtle", "nt", "xml", "json-ld"]:
        graph = Graph()
        try:
            graph.parse(data=text, format=fmt)
            return graph
        except Exception:
            continue
    snippet = text[:300].replace("\n", " ")
    raise EndpointQueryError(f"Could not parse RDF response ({content_type or 'unknown content type'}): {snippet}")


def query_endpoint_graph(endpoint: str, sparql: str, timeout: int) -> tuple[Graph, str]:
    errors: list[str] = []
    for candidate in endpoint_candidates(endpoint):
        for method in ("POST", "GET"):
            try:
                raw, content_type = request_endpoint_rdf(candidate, sparql, timeout, method)
                return parse_rdf_response(raw, content_type), candidate
            except urllib.error.HTTPError as exc:
                errors.append(f"{method} {candidate}: HTTP {exc.code}")
                if exc.code == 404 and candidate.endswith("/"):
                    break
            except Exception as exc:
                errors.append(f"{method} {candidate}: {exc}")
    detail = "; ".join(errors[-4:]) if errors else "endpoint graph query failed"
    raise EndpointQueryError(detail)


def execute_endpoint_sparql(endpoint: str, sparql: str, timeout: int, row_limit: int) -> tuple[bool, Any, str]:
    keyword = first_query_keyword(sparql)
    if keyword not in {"SELECT", "ASK"}:
        return False, "Only SELECT and ASK queries are supported for endpoint validation", endpoint

    query = ensure_select_limit(sparql, row_limit)
    try:
        payload, endpoint_used = query_endpoint_json(endpoint, query, timeout)
    except EndpointQueryError as exc:
        return False, str(exc), endpoint

    if "boolean" in payload:
        return True, {"ask": bool(payload["boolean"])}, endpoint_used
    bindings = payload.get("results", {}).get("bindings", [])
    if not isinstance(bindings, list):
        return False, "Endpoint JSON response did not contain a SPARQL bindings list", endpoint_used
    return True, bindings, endpoint_used


QUESTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "by",
    "for",
    "from",
    "have",
    "in",
    "is",
    "list",
    "of",
    "or",
    "that",
    "the",
    "their",
    "to",
    "what",
    "which",
    "with",
}


def question_token_set(text: str) -> set[str]:
    text = re.sub(r"\blc[\s-]?ms\b", "lcms", text.lower())
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text)
        if token not in QUESTION_STOPWORDS and len(token) > 1
    }


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def sparql_shape_signature(sparql: str) -> str:
    lines = []
    for raw_line in sparql.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(PREFIX|BASE)\b", line, flags=re.I):
            continue
        lines.append(line)
    normalized = " ".join(lines)
    normalized = re.sub(r"<[^>]+>", "<IRI>", normalized)
    normalized = re.sub(r'"(?:\\.|[^"\\])*"', '"LITERAL"', normalized)
    normalized = re.sub(r"'(?:\\.|[^'\\])*'", "'LITERAL'", normalized)
    normalized = re.sub(r"\?[A-Za-z_][\w-]*", "?var", normalized)
    normalized = re.sub(r"\b\d+(?:\.\d+)?\b", "NUMBER", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.lower().strip()


def bounded_text(value: Any, limit: int = 4000) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def safe_error_text(exc: Exception, api_key: str = "") -> str:
    text = str(exc).replace("\n", " ").strip()
    if api_key:
        text = text.replace(api_key, "[redacted]")
    return bounded_text(text, 800)


def parse_json_object(text: str) -> dict:
    text = text.strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return {}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def clamp_judge_score(value: Any) -> int | None:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return min(5, max(1, score))


def normalize_judge_response(raw_response: str, model: str) -> dict:
    payload = parse_json_object(raw_response)
    if not payload:
        return {
            "status": "parse_error",
            "model": model,
            "message": "Judge response was not valid JSON.",
            "raw_response": bounded_text(raw_response, 4000),
        }
    raw_scores = payload.get("scores") if isinstance(payload.get("scores"), dict) else {}
    scores = {
        "naturalness": clamp_judge_score(raw_scores.get("naturalness")),
        "answerability": clamp_judge_score(raw_scores.get("answerability")),
        "sparql_alignment": clamp_judge_score(raw_scores.get("sparql_alignment")),
        "scientific_usefulness": clamp_judge_score(raw_scores.get("scientific_usefulness")),
    }
    decision = str(payload.get("decision") or "review").strip().lower()
    if decision not in {"pass", "review", "fail"}:
        decision = "review"
    concerns = payload.get("concerns")
    if not isinstance(concerns, list):
        concerns = []
    return {
        "status": "completed",
        "model": model,
        "decision": decision,
        "overall_score": clamp_judge_score(payload.get("overall_score", payload.get("overall"))),
        "scores": scores,
        "rationale": bounded_text(payload.get("rationale") or payload.get("reason") or "", 1200),
        "concerns": [bounded_text(item, 300) for item in concerns[:6]],
        "raw_response": bounded_text(raw_response, 4000),
    }


def summarize_validation_result(result: Any, row_limit: int = 5) -> str:
    if isinstance(result, dict) and "ask" in result:
        return f"ASK result: {bool(result['ask'])}"
    if isinstance(result, list):
        preview = result[:row_limit]
        return yaml.safe_dump({"row_count": len(result), "sample_rows": preview}, sort_keys=False, allow_unicode=True)
    return bounded_text(result, 1200)


def build_judge_prompt(question: dict, endpoint: str, validation_result: Any) -> str:
    question_text = extract_question_text(question)
    sparql = extract_sparql(question)
    features = question.get("features") or []
    classes = question.get("classes") or []
    properties = question.get("properties") or []
    validation_summary = summarize_validation_result(validation_result)
    return f"""Evaluate this generated question-SPARQL pair.

Target endpoint:
{endpoint}

Generated natural-language question:
{question_text}

Generated SPARQL:
```sparql
{sparql}
```

Parsed metadata:
- features: {features}
- classes: {classes}
- properties: {properties}

Validation result summary:
```yaml
{validation_summary}
```

Score the pair on 1-5 scales:
- naturalness: is the question natural and human-like?
- answerability: is the question answerable from the validation result?
- sparql_alignment: does the SPARQL answer exactly the question?
- scientific_usefulness: is the question useful for a scientist or dataset user?

Return only JSON with this shape:
{{
  "decision": "pass|review|fail",
  "overall_score": 1,
  "scores": {{
    "naturalness": 1,
    "answerability": 1,
    "sparql_alignment": 1,
    "scientific_usefulness": 1
  }},
  "rationale": "short explanation",
  "concerns": ["optional issue"]
}}
"""


def judge_generated_question(question: dict, endpoint: str, validation_result: Any,
                             model: str, api_key: str) -> dict:
    prompt = build_judge_prompt(question, endpoint, validation_result)
    raw_response = call_openrouter(
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model,
        api_key,
    )
    result = normalize_judge_response(raw_response, model)
    result["prompt_characters"] = len(prompt)
    return result


def duplicate_reasons(question_text: str, sparql: str,
                      accepted_question_tokens: list[set[str]],
                      accepted_sparql_shapes: set[str],
                      threshold: float) -> list[str]:
    reasons: list[str] = []
    tokens = question_token_set(question_text)
    for idx, prior_tokens in enumerate(accepted_question_tokens, start=1):
        similarity = jaccard_similarity(tokens, prior_tokens)
        if similarity >= threshold:
            reasons.append(f"question text is too similar to accepted question {idx} ({similarity:.2f})")
            break
    shape = sparql_shape_signature(sparql)
    if shape and shape in accepted_sparql_shapes:
        reasons.append("SPARQL shape duplicates an accepted query")
    return reasons


def existing_generated_signatures(dataset_dir: Path, endpoint: str) -> tuple[list[set[str]], set[str], int]:
    gen_dir = dataset_dir / "generated"
    question_tokens: list[set[str]] = []
    sparql_shapes: set[str] = set()
    if not gen_dir.exists():
        return question_tokens, sparql_shapes, 0

    for path in sorted(gen_dir.glob("*.yml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        dataset_endpoint = ""
        if isinstance(data.get("dataset"), dict):
            dataset_endpoint = str(data["dataset"].get("endpoint") or "").strip()
        raw_questions = data.get("questions")
        if isinstance(raw_questions, dict):
            questions = [raw_questions]
        elif isinstance(raw_questions, list):
            questions = [item for item in raw_questions if isinstance(item, dict)]
        else:
            questions = []
        for question in questions:
            question_endpoint = str(question.get("endpoint") or dataset_endpoint).strip()
            if question_endpoint and not same_endpoint(question_endpoint, endpoint):
                continue
            text = extract_question_text(question)
            sparql = extract_sparql(question)
            if text:
                question_tokens.append(question_token_set(text))
            shape = sparql_shape_signature(sparql)
            if shape:
                sparql_shapes.add(shape)
    return question_tokens, sparql_shapes, len(question_tokens)


def endpoint_for_anchor(anchor: dict, cfg: dict, override: str | None) -> str:
    if override:
        return override
    endpoints = endpoint_values(anchor, cfg)
    if not endpoints:
        raise ValueError(f"Anchor {anchor.get('id')} has no endpoint")
    return endpoints[0]


def endpoint_for_dataset(cfg: dict, seed_pool: list[dict], override: str | None) -> str:
    if override:
        return override.strip()
    configured = configured_dataset_endpoint(cfg)
    if configured:
        return configured
    endpoints = unique_entry_endpoints(seed_pool)
    if len(endpoints) == 1:
        return endpoints[0]
    if len(endpoints) > 1:
        preview = ", ".join(endpoints[:5])
        if len(endpoints) > 5:
            preview += f", ... ({len(endpoints)} total)"
        raise ValueError(
            "Dataset has multiple target endpoints and no dataset-wide endpoint. "
            f"Pass --endpoint or --endpoint-filter to choose one endpoint. Found: {preview}"
        )
    raise ValueError("No endpoint URL found in dataset config or imported examples")


def sample_few_shot_examples(pool: list[dict], k: int, rng: random.Random) -> list[dict]:
    if not pool or k <= 0:
        return []
    return rng.sample(pool, min(k, len(pool)))


def few_shot_examples_yaml(examples: list[dict]) -> str:
    return yaml.dump({"questions": examples}, default_flow_style=False, allow_unicode=True, sort_keys=False)


def build_endpoint_prompt(cfg: dict, endpoint: str, examples_yaml: str,
                          bootstrap_turtle: str = "") -> str:
    name = cfg.get("name") or "endpoint-dataset"
    domain = cfg.get("domain") or "generic"
    prefix = cfg.get("prefix") or ""
    vocab_ns = cfg.get("vocab_namespace") or ""
    prefix_line = f"- Preferred dataset prefix: {prefix}: <{vocab_ns}>" if prefix and vocab_ns else "- Preferred dataset prefix: use prefixes from the examples."
    if bootstrap_turtle.strip():
        context_instruction = """Use the fresh endpoint subgraph below as the grounding context. Use the few-shot examples only as
question-SPARQL style guidance; do not copy their concrete task."""
    else:
        context_instruction = """No endpoint subgraph context is included in this prompt. Use the few-shot examples only as
question-SPARQL style/schema guidance; do not copy their concrete task."""
    bootstrap_block = ""
    if bootstrap_turtle.strip():
        bootstrap_block = f"""
Fresh endpoint subgraph sample:
```turtle
{bootstrap_turtle.strip()}
```
"""
    return f"""Write exactly ONE new natural-language question and SPARQL query for this remote endpoint dataset.

Dataset:
- Name: {name}
- Domain: {domain}
- Target endpoint: {endpoint}
{prefix_line}

Endpoint subgraph context:
{context_instruction}
{bootstrap_block}

Task:
- Write a new English question that is answerable on the target endpoint and sounds like something a scientist or dataset user would naturally ask.
- Prefer natural domain wording over schema wording; do not expose raw IRIs, prefixes, SPARQL syntax, or implementation terms in the question text.
- Avoid template-like wording such as "What is the label of ..." unless the label itself is the scientifically meaningful answer.
- Write a valid SPARQL query for that endpoint.
- Prefer SELECT queries. ASK is allowed when natural.
- Ground the query in concrete IRIs, classes, and properties that appear in the fresh endpoint subgraph whenever it is available.
- Prefer VALUES or direct IRI triple patterns for resources from the fresh subgraph.
- Avoid using exact label FILTER clauses as the main way to identify a resource; labels are useful display text but are not reliable join keys.
- Do not ask about a label unless the query pattern is known from the fresh subgraph to return that label.
- Do not write SPARQL UPDATE, INSERT, DELETE, LOAD, CLEAR, DROP, CREATE, MOVE, COPY, or ADD.
- If the query uses SERVICE, include the SERVICE endpoint explicitly.
- The query must be specific enough to return at least one result when validated.
- Output ONLY the YAML block below; do not use markdown fences or add commentary.

Output format:
  - id: 0
    question:
      en: <your natural language question>
    features:
      - SELECT
      - <other features if used: COUNT, ASK, FILTER, OPTIONAL, SERVICE, etc.>
    classes:
      - <class terms used, if clear>
    properties:
      - <property terms used, if clear>
    query:
      sparql: |
        <your SPARQL query>

Few-shot examples:
{examples_yaml}
"""


def triple_sort_key(triple: tuple[Any, Any, Any]) -> tuple[str, str, str]:
    return (str(triple[0]), str(triple[1]), str(triple[2]))


def copy_namespaces(source: Graph, target: Graph) -> None:
    for prefix, namespace in source.namespaces():
        target.bind(prefix, namespace)


def is_resource_node(term: Any) -> bool:
    return isinstance(term, (URIRef, BNode))


def resource_nodes(graph: Graph) -> list[Any]:
    nodes = set(graph.subjects())
    nodes.update(obj for obj in graph.objects() if is_resource_node(obj))
    return sorted(nodes, key=str)


def adjacent_triples(graph: Graph, node: Any) -> list[tuple[Any, Any, Any]]:
    triples = set(graph.triples((node, None, None)))
    triples.update(graph.triples((None, None, node)))
    return sorted(triples, key=triple_sort_key)


def build_construct_query(iri: str, per_seed_entity_limit: int, include_labels: bool) -> str:
    iri_term = safe_sparql_iri(iri)
    if iri_term is None:
        raise ValueError(f"Unsupported IRI value: {iri}")

    label_construct = ""
    label_where = ""
    if include_labels:
        label_construct = """
  ?s rdfs:label ?s_label .
  ?o rdfs:label ?o_label .
  %s rdfs:label ?self_label .""" % iri_term
        label_where = """
    OPTIONAL { ?s rdfs:label ?s_label . }
    OPTIONAL { ?o rdfs:label ?o_label . }
    OPTIONAL { %s rdfs:label ?self_label . }""" % iri_term

    return f"""PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

CONSTRUCT {{
  {iri_term} ?p ?o .
  ?s ?pin {iri_term} .
  {iri_term} a ?type .{label_construct}
}}
WHERE {{
  {{
    {iri_term} ?p ?o .
  }}
  UNION
  {{
    ?s ?pin {iri_term} .
  }}
  UNION
  {{
    {iri_term} a ?type .
  }}{label_where}
}}
LIMIT {per_seed_entity_limit}
"""


def sample_bootstrap_subgraph(graph: Graph, max_triples: int, rng: random.Random,
                              max_seed_entities: int) -> Graph:
    """Sample a small, diverse RDF context from an endpoint bootstrap cache."""
    subgraph = Graph()
    copy_namespaces(graph, subgraph)
    if max_triples <= 0 or not graph:
        return subgraph

    limit = min(max_triples, len(graph))
    starts = resource_nodes(graph)
    if not starts:
        return subgraph
    rng.shuffle(starts)

    seed_entity_count = min(max(1, max_seed_entities), limit, len(starts))
    triples_per_seed_entity = max(1, (limit + seed_entity_count - 1) // seed_entity_count)
    sampled_seed_entities = 0

    for start in starts:
        if len(subgraph) >= limit or sampled_seed_entities >= seed_entity_count:
            break

        before = len(subgraph)
        seed_entity_limit = min(limit, before + triples_per_seed_entity)
        queue = [start]
        seen = {start}

        while queue and len(subgraph) < seed_entity_limit:
            node = queue.pop(0)
            for triple in adjacent_triples(graph, node):
                if len(subgraph) >= seed_entity_limit:
                    break
                if triple in subgraph:
                    continue
                subgraph.add(triple)
                for neighbor in (triple[0], triple[2]):
                    if is_resource_node(neighbor) and neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)

        if len(subgraph) > before:
            sampled_seed_entities += 1

    if len(subgraph) < limit:
        remaining = [
            triple
            for triple in sorted(graph.triples((None, None, None)), key=triple_sort_key)
            if triple not in subgraph
        ]
        rng.shuffle(remaining)
        for triple in remaining:
            if len(subgraph) >= limit:
                break
            subgraph.add(triple)

    return subgraph


def load_bootstrap_turtle(path: Path, max_triples: int, rng: random.Random,
                          max_seed_entities: int) -> str:
    if max_triples <= 0 or not path.exists():
        return ""
    graph = load_kg([path])
    if not graph:
        return ""
    subgraph = sample_bootstrap_subgraph(graph, min(max_triples, len(graph)), rng, max_seed_entities)
    if not subgraph:
        return ""
    return subgraph_to_turtle(subgraph)


def load_existing_bootstrap_graph(path: Path) -> Graph:
    graph = Graph()
    if path.exists():
        graph.parse(str(path), format=format_for_path(path))
    return graph


def merge_graph(target: Graph, source: Graph) -> int:
    before = len(target)
    for triple in source:
        target.add(triple)
    return len(target) - before


def select_seed_entity_iris(graph: Graph, max_seed_entities: int, rng: random.Random,
                            excluded_iris: set[str] | None = None) -> list[str]:
    skipped_prefixes = (
        "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "http://www.w3.org/2000/01/rdf-schema#",
        "http://www.w3.org/2001/XMLSchema#",
        "http://www.w3.org/2002/07/owl#",
    )
    object_counts: dict[Any, int] = {}
    subject_counts: dict[Any, int] = {}
    for subject, _, obj in graph:
        if is_resource_node(subject):
            subject_counts[subject] = subject_counts.get(subject, 0) + 1
        if is_resource_node(obj):
            object_counts[obj] = object_counts.get(obj, 0) + 1

    candidates = []
    for node in resource_nodes(graph):
        iri = str(node)
        if safe_sparql_iri(iri) is None:
            continue
        if iri.startswith(skipped_prefixes):
            continue
        degree = subject_counts.get(node, 0) + object_counts.get(node, 0)
        score = degree
        if object_counts.get(node, 0):
            score += 100
        candidates.append((score, iri))
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: item[0], reverse=True)
    preferred = [item for item in candidates if not excluded_iris or item[1] not in excluded_iris]
    selected = preferred[:max_seed_entities]
    if len(selected) < max_seed_entities:
        selected_iris = {iri for _, iri in selected}
        selected.extend(item for item in candidates if item[1] not in selected_iris)
    return [iri for _, iri in selected[:max_seed_entities]]


def fetch_fresh_bootstrap_turtle(path: Path, endpoint: str, max_triples: int,
                                 max_seed_entities: int, per_seed_entity_limit: int,
                                 timeout: int, rng: random.Random,
                                 include_labels: bool, grow_cache: bool,
                                 excluded_seed_entities: set[str] | None = None) -> tuple[str, dict]:
    cache_graph = load_existing_bootstrap_graph(path)
    record: dict[str, Any] = {
        "bootstrap_kg": str(path),
        "endpoint": endpoint,
        "seed_entities": [],
        "triples_before": len(cache_graph),
        "fresh_triples": 0,
        "new_cache_triples": 0,
        "errors": [],
    }
    if not cache_graph:
        record["skipped"] = "bootstrap KG is missing or empty"
        return "", record

    seed_entities = select_seed_entity_iris(cache_graph, max_seed_entities, rng, excluded_seed_entities)
    record["seed_entities"] = seed_entities
    if not seed_entities:
        record["skipped"] = "bootstrap KG has no usable HTTP seed entities"
        return "", record

    fresh_graph = Graph()
    copy_namespaces(cache_graph, fresh_graph)
    for iri in seed_entities:
        construct = build_construct_query(iri, per_seed_entity_limit, include_labels)
        seed_record: dict[str, Any] = {"iri": iri}
        try:
            subgraph, endpoint_used = query_endpoint_graph(endpoint, construct, timeout)
        except EndpointQueryError as exc:
            seed_record["error"] = str(exc)
            record["errors"].append(seed_record)
            continue

        added_to_fresh = merge_graph(fresh_graph, subgraph)
        seed_record.update(
            {
                "endpoint": endpoint_used,
                "triples_returned": len(subgraph),
                "fresh_triples_added": added_to_fresh,
            }
        )
        record.setdefault("expanded", []).append(seed_record)

    record["fresh_triples"] = len(fresh_graph)
    if not fresh_graph:
        record["skipped"] = "fresh endpoint expansion returned no triples"
        return "", record

    if grow_cache:
        record["new_cache_triples"] = merge_graph(cache_graph, fresh_graph)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache_graph.serialize(destination=str(path), format=format_for_path(path))
        record["triples_after"] = len(cache_graph)
    else:
        record["triples_after"] = len(cache_graph)

    prompt_graph = sample_bootstrap_subgraph(fresh_graph, max_triples, rng, max_seed_entities)
    turtle = subgraph_to_turtle(prompt_graph) if prompt_graph else ""
    record["prompt_triples"] = len(prompt_graph)
    record["prompt_characters"] = len(turtle)
    return turtle, record


def generated_dataset_meta(cfg: dict, endpoint: str, model: str) -> dict:
    return {
        "id": cfg.get("id") or cfg.get("source_repo") or cfg.get("name") or "endpoint-dataset",
        "name": cfg.get("name") or "endpoint-dataset",
        "kind": "endpoint",
        "endpoint": endpoint,
        "model": model,
    }


def write_generated_questions(path: Path, cfg: dict, endpoint: str, model: str,
                              questions: list[dict]) -> None:
    out_data = {"dataset": generated_dataset_meta(cfg, endpoint, model), "questions": questions}
    with open(path, "w", encoding="utf-8") as f:
        f.write("# yamllint disable rule:line-length\n---\n")
        yaml.safe_dump(out_data, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate question-SPARQL pairs for endpoint datasets")
    parser.add_argument("--dataset", required=True,
                        help="Endpoint dataset name under datasets/, or a path to a dataset dir")
    parser.add_argument("--num-questions", type=int, default=10, help="Number of questions to generate")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for few-shot and bootstrap seed-entity selection")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model")
    parser.add_argument("--api-key", default="", help="OpenRouter API key override (else OPENROUTER_API_KEY/.env)")
    parser.add_argument("--judge", action="store_true",
                        help="Run an LLM-as-Judge scorecard for each accepted generated pair and store it in the YAML")
    parser.add_argument("--judge-model", default="",
                        help="OpenRouter model for --judge (default: same as --model)")
    parser.add_argument("--judge-min-score", type=int, default=0,
                        help="When --judge is enabled, reject pairs whose overall judge score is below this 1-5 threshold")
    parser.add_argument("--num-prompt-examples", type=int, default=5, metavar="K",
                        help="Few-shot examples sampled from the dataset seed pool")
    parser.add_argument("--allow-duplicates", action="store_true",
                        help="Allow near-duplicate question text and duplicate SPARQL shapes within one run")
    parser.add_argument("--duplicate-question-threshold", type=float, default=0.75,
                        help="Jaccard threshold for rejecting near-duplicate generated questions")
    parser.add_argument("--context-example-id", default="", help=argparse.SUPPRESS)
    parser.add_argument("--include-federated-context", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-anchor-reuse", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--endpoint", default="", help="Override endpoint URL for subgraph expansion and validation")
    parser.add_argument("--endpoint-filter", default="",
                        help="Restrict few-shot examples to entries targeting this endpoint; also used as endpoint when --endpoint is omitted")
    parser.add_argument("--timeout", type=int, default=30, help="Endpoint HTTP timeout in seconds")
    parser.add_argument("--context-bindings", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--validation-limit", type=int, default=5,
                        help="LIMIT appended to generated SELECT queries during validation when no LIMIT is present")
    parser.add_argument("--bootstrap-kg", default="kg/bootstrap.ttl",
                        help="Optional local bootstrapped RDF cache, relative to dataset dir unless absolute")
    parser.add_argument("--bootstrap-triples", type=int, default=50,
                        help="Maximum triples sampled from --bootstrap-kg for the prompt (0 disables)")
    parser.add_argument("--bootstrap-seed-entities", dest="bootstrap_seed_entities", type=int, default=5, metavar="N",
                        help="Maximum seed entities used to sample neighborhoods from --bootstrap-kg")
    parser.add_argument("--bootstrap-components", dest="bootstrap_seed_entities", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed-entity-construct-limit", type=int, default=40,
                        help="LIMIT for each fresh one-hop CONSTRUCT query around a bootstrap seed entity")
    parser.add_argument("--no-bootstrap-labels", action="store_true",
                        help="Do not request rdfs:label triples when expanding bootstrap seed entities")
    parser.add_argument("--no-grow-bootstrap-kg", action="store_true",
                        help="Fetch a fresh prompt subgraph but do not merge it into --bootstrap-kg")
    parser.add_argument("--no-rotate-seed-entities", action="store_true",
                        help="Do not avoid seed entities already used in earlier attempts")
    parser.add_argument("--no-bootstrap-context", action="store_true",
                        help="Do not include local bootstrapped KG context even if it exists")
    parser.add_argument("--out", default="",
                        help="Output YAML path (default: datasets/<name>/generated/questions_<name>_endpoint_generated_<timestamp>.yml)")
    parser.add_argument("--log", default="",
                        help="Markdown log path (default: beside --out when provided, otherwise the dataset generated directory)")
    parser.add_argument("--max-attempts", type=int, default=0,
                        help="Maximum generation attempts (default: four times --num-questions)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and print one prompt without endpoint, OpenRouter, or output writes")
    args = parser.parse_args()

    if args.num_questions < 1:
        print("--num-questions must be at least 1", file=sys.stderr)
        sys.exit(1)
    if args.num_prompt_examples < 0:
        print("--num-prompt-examples must be non-negative", file=sys.stderr)
        sys.exit(1)
    if not 0 <= args.duplicate_question_threshold <= 1:
        print("--duplicate-question-threshold must be between 0 and 1", file=sys.stderr)
        sys.exit(1)
    if args.bootstrap_triples < 0:
        print("--bootstrap-triples must be non-negative", file=sys.stderr)
        sys.exit(1)
    if args.bootstrap_seed_entities < 1:
        print("--bootstrap-seed-entities must be at least 1", file=sys.stderr)
        sys.exit(1)
    if args.seed_entity_construct_limit < 1:
        print("--seed-entity-construct-limit must be at least 1", file=sys.stderr)
        sys.exit(1)
    if args.max_attempts < 0:
        print("--max-attempts must be non-negative", file=sys.stderr)
        sys.exit(1)
    if not 0 <= args.judge_min_score <= 5:
        print("--judge-min-score must be between 0 and 5", file=sys.stderr)
        sys.exit(1)

    dataset_dir = resolve_dataset_dir(ROOT, args.dataset)
    if dataset_dir is None:
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)
    cfg = load_dataset_config(dataset_dir)
    name = cfg.get("name") or dataset_dir.name
    if cfg.get("kind") != "endpoint":
        print(f"Dataset '{name}' has kind '{cfg.get('kind', 'local-kg')}'. This script only handles kind: endpoint.", file=sys.stderr)
        sys.exit(2)

    seed_path = dataset_dir / (cfg.get("seed_questions") or "seed_questions.yml")
    if not seed_path.exists():
        print(f"Seed questions not found: {seed_path}. Run import_examples.py for this dataset first.", file=sys.stderr)
        sys.exit(1)
    seed_pool = load_questions(seed_path)
    if not seed_pool:
        print(f"No usable seed questions found in {seed_path}", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    if args.context_example_id or args.include_federated_context or args.max_anchor_reuse:
        print(
            "Warning: anchor-context options are ignored by generate_endpoint_questions.py; "
            "anchors are only used by bootstrap_endpoint_kg.py.",
            file=sys.stderr,
        )
    api_key = ""
    if not args.dry_run:
        api_key = args.api_key or os.environ.get(OPENROUTER_API_KEY_ENV)
        if not api_key:
            print(f"Set {OPENROUTER_API_KEY_ENV} or pass --api-key", file=sys.stderr)
            sys.exit(1)

    bootstrap_path = Path(args.bootstrap_kg).expanduser()
    if not bootstrap_path.is_absolute():
        bootstrap_path = dataset_dir / bootstrap_path

    endpoint_override = args.endpoint or args.endpoint_filter or None
    try:
        endpoint = endpoint_for_dataset(cfg, seed_pool, endpoint_override)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    should_filter_examples = bool(args.endpoint_filter) or bool(
        endpoint_override and not configured_dataset_endpoint(cfg)
    )
    if should_filter_examples:
        endpoint_filter = args.endpoint_filter or endpoint
        filtered_seed_pool = filter_entries_by_endpoint(seed_pool, endpoint_filter)
        if not filtered_seed_pool:
            print(f"No imported seed questions target endpoint: {endpoint_filter}", file=sys.stderr)
            sys.exit(1)
        seed_pool = filtered_seed_pool

    if args.dry_run:
        examples = sample_few_shot_examples(seed_pool, args.num_prompt_examples, rng)
        examples_yaml = few_shot_examples_yaml(examples)
        bootstrap_turtle = ""
        if not args.no_bootstrap_context:
            try:
                bootstrap_turtle = load_bootstrap_turtle(
                    bootstrap_path,
                    args.bootstrap_triples,
                    rng,
                    args.bootstrap_seed_entities,
                )
            except Exception as exc:
                print(f"Warning: could not load bootstrap KG context from {bootstrap_path}: {exc}", file=sys.stderr)
        prompt = build_endpoint_prompt(cfg, endpoint, examples_yaml, bootstrap_turtle)
        print(prompt)
        return

    if not args.no_bootstrap_context and not bootstrap_path.exists():
        print(
            f"Bootstrap KG not found: {bootstrap_path}. "
            "Run bootstrap_endpoint_kg.py first or pass --no-bootstrap-context.",
            file=sys.stderr,
        )
        sys.exit(1)

    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    gen_dir = dataset_dir / "generated"
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        gen_dir.mkdir(parents=True, exist_ok=True)
        out_path = gen_dir / f"questions_{name}_endpoint_generated_{timestamp}.yml"
    if args.log:
        log_path = Path(args.log).expanduser().resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
    elif args.out:
        log_path = out_path.with_name(f"{out_path.stem}_log.md")
    else:
        log_path = gen_dir / f"generate_endpoint_questions_log_{timestamp}.md"

    new_questions: list[dict] = []
    if args.allow_duplicates:
        accepted_question_tokens: list[set[str]] = []
        accepted_sparql_shapes: set[str] = set()
        prior_generated_count = 0
    else:
        accepted_question_tokens, accepted_sparql_shapes, prior_generated_count = existing_generated_signatures(
            dataset_dir,
            endpoint,
        )
    used_seed_entities: set[str] = set()
    last_endpoint = ""
    attempts = 0
    max_attempts = args.max_attempts or args.num_questions * 4
    next_id = 1

    with open(log_path, "w", encoding="utf-8") as log_file:
        def log(msg: str) -> None:
            log_file.write(msg + "\n")
            log_file.flush()

        log(f"# Generate endpoint questions log - {timestamp}\n")
        log(f"- Dataset: {name}")
        log(f"- Endpoint: {endpoint}")
        log(f"- Target questions: {args.num_questions}")
        log(f"- Model: {args.model}")
        log(f"- LLM-as-Judge: {'enabled' if args.judge else 'disabled'}")
        if args.judge:
            log(f"- Judge model: {args.judge_model or args.model}")
            log(f"- Judge minimum score: {args.judge_min_score or 'disabled'}")
        log(f"- Seed: {args.seed}")
        log("- Anchor context: disabled; Step 2 uses bootstrap seed entities only")
        log(f"- Duplicate guard: {'disabled' if args.allow_duplicates else 'enabled'}")
        if not args.allow_duplicates:
            log(f"- Prior generated questions checked for duplicates: {prior_generated_count}")
        log(f"- Duplicate question threshold: {args.duplicate_question_threshold}\n")
        log(f"- Bootstrap KG: {bootstrap_path if not args.no_bootstrap_context else 'disabled'}")
        log(f"- Bootstrap growth: {'disabled' if args.no_grow_bootstrap_kg else 'enabled'}")
        log(f"- Bootstrap seed entity rotation: {'disabled' if args.no_rotate_seed_entities else 'enabled'}")
        log(f"- Bootstrap seed entities per attempt: {args.bootstrap_seed_entities}")
        log(f"- Bootstrap prompt triple limit: {args.bootstrap_triples}\n")

        while len(new_questions) < args.num_questions and attempts < max_attempts:
            attempts += 1
            label = f"Question {next_id}/{args.num_questions}"
            examples = sample_few_shot_examples(seed_pool, args.num_prompt_examples, rng)
            examples_yaml = few_shot_examples_yaml(examples)

            bootstrap_record: dict[str, Any] = {"skipped": "bootstrap context disabled"}
            bootstrap_turtle = ""
            if not args.no_bootstrap_context:
                print(f"  [{label}] Attempt {attempts} | Fetching fresh endpoint subgraph...", file=sys.stderr)
                bootstrap_turtle, bootstrap_record = fetch_fresh_bootstrap_turtle(
                    bootstrap_path,
                    endpoint,
                    args.bootstrap_triples,
                    args.bootstrap_seed_entities,
                    args.seed_entity_construct_limit,
                    args.timeout,
                    rng,
                    include_labels=not args.no_bootstrap_labels,
                    grow_cache=not args.no_grow_bootstrap_kg,
                    excluded_seed_entities=None if args.no_rotate_seed_entities else used_seed_entities,
                )
                used_seed_entities.update(str(iri) for iri in bootstrap_record.get("seed_entities") or [])
                if not bootstrap_turtle:
                    detail = bootstrap_record.get("skipped") or "no prompt triples"
                    print(f"  [{label}] Skipped LLM attempt: {detail}.", file=sys.stderr)
                    log(f"## Attempt {attempts} (target question id {next_id})")
                    log("### Bootstrap subgraph")
                    for line in yaml.safe_dump(bootstrap_record, default_flow_style=False, sort_keys=False).splitlines():
                        log("    " + line)
                    log(f"### Outcome: Rejected - bootstrap subgraph unavailable: {detail}\n")
                    continue

            prompt = build_endpoint_prompt(cfg, endpoint, examples_yaml, bootstrap_turtle)
            print(f"  [{label}] Attempt {attempts} | Asking LLM...", file=sys.stderr)
            log(f"## Attempt {attempts} (target question id {next_id})")
            log("### Few-shot examples")
            log("    ids:")
            for example in examples:
                log(f"    - {example.get('id')}")
            log("")
            log("### Bootstrap subgraph")
            for line in yaml.safe_dump(bootstrap_record, default_flow_style=False, sort_keys=False).splitlines():
                log("    " + line)
            log("")
            log("### Prompt")
            for line in prompt.splitlines():
                log("    " + line)
            log("")

            try:
                response = call_openrouter(
                    [
                        {"role": "system", "content": ENDPOINT_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    args.model,
                    api_key,
                )
            except Exception as exc:
                print(f"  [{label}] API error: {exc}", file=sys.stderr)
                log(f"### Outcome: Rejected - API error: {str(exc).replace(chr(10), ' ')}\n")
                continue

            log("### LLM response")
            for line in response.splitlines():
                log("    " + line)
            log("")

            q = parse_single_question(response)
            if not q:
                print(f"  [{label}] Rejected: could not parse YAML.", file=sys.stderr)
                log("### Outcome: Rejected - could not parse YAML\n")
                continue
            q = normalize_question_entry(q, next_id)
            sparql = q["query"].get("sparql", "").strip()
            if not sparql:
                print(f"  [{label}] Rejected: empty SPARQL.", file=sys.stderr)
                log("### Outcome: Rejected - empty SPARQL\n")
                continue

            if not args.allow_duplicates:
                reasons = duplicate_reasons(
                    extract_question_text(q),
                    sparql,
                    accepted_question_tokens,
                    accepted_sparql_shapes,
                    args.duplicate_question_threshold,
                )
                if reasons:
                    detail = "; ".join(reasons)
                    print(f"  [{label}] Rejected: duplicate - {detail}", file=sys.stderr)
                    log(f"### Outcome: Rejected - duplicate guard: {detail}\n")
                    continue

            services = service_endpoints(sparql)
            federated = bool(services or re.search(r"\bSERVICE\b", sparql, flags=re.I))
            print(f"  [{label}] Validating generated SPARQL...", file=sys.stderr)
            ok, result, endpoint_used = execute_endpoint_sparql(endpoint, sparql, args.timeout, args.validation_limit)
            if not ok:
                print(f"  [{label}] Rejected: endpoint error - {result}", file=sys.stderr)
                log(f"### Outcome: Rejected - endpoint error: {str(result).replace(chr(10), ' ')}\n")
                continue
            if isinstance(result, dict) and "ask" in result:
                if not result["ask"]:
                    print(f"  [{label}] Rejected: ASK returned false.", file=sys.stderr)
                    log("### Outcome: Rejected - ASK returned false\n")
                    continue
            elif not result:
                print(f"  [{label}] Rejected: SELECT returned no results.", file=sys.stderr)
                log("### Outcome: Rejected - SELECT returned no results\n")
                continue

            validation_bindings = result if isinstance(result, list) else []
            q["validation"] = {
                "status": "accepted",
                "accepted": True,
                "message": "Validation passed",
                "row_count": len(result) if isinstance(result, list) else 1,
                "bindings": validation_bindings,
            }
            if isinstance(result, dict) and "ask" in result:
                q["validation"]["ask"] = bool(result["ask"])

            keyword = first_query_keyword(sparql) or "SELECT"
            q["features"] = q.get("features") or sparql_features(keyword, sparql, federated)
            if not q.get("classes") or not q.get("properties"):
                classes, properties = infer_used_terms(sparql)
                if not q.get("classes"):
                    q["classes"] = classes
                if not q.get("properties"):
                    q["properties"] = properties
            q["endpoint"] = endpoint_used
            q["federated"] = federated
            if services:
                q["federates_with"] = services
            q["source"] = {
                "few_shot_example_ids": [example.get("id") for example in examples],
                "bootstrap_seed_entities": bootstrap_record.get("seed_entities") or [],
            }
            if args.judge:
                judge_model = args.judge_model or args.model
                print(f"  [{label}] Running LLM-as-Judge with {judge_model}...", file=sys.stderr)
                try:
                    q["llm_judge"] = judge_generated_question(q, endpoint_used, result, judge_model, api_key)
                except Exception as exc:
                    q["llm_judge"] = {
                        "status": "failed",
                        "model": judge_model,
                        "message": safe_error_text(exc, api_key),
                    }
                log("### LLM-as-Judge")
                for line in yaml.safe_dump(q.get("llm_judge") or {}, default_flow_style=False, sort_keys=False).splitlines():
                    log("    " + line)
                log("")
                judge_score = q["llm_judge"].get("overall_score")
                judge_status = q["llm_judge"].get("status")
                if args.judge_min_score and (
                    judge_status != "completed" or
                    judge_score is None or
                    int(judge_score) < args.judge_min_score
                ):
                    detail = (
                        f"judge score {judge_score if judge_score is not None else 'unavailable'} "
                        f"below {args.judge_min_score}"
                    )
                    print(f"  [{label}] Rejected: {detail}.", file=sys.stderr)
                    log(f"### Outcome: Rejected - LLM-as-Judge quality gate: {detail}\n")
                    continue

            new_questions.append(q)
            accepted_question_tokens.append(question_token_set(extract_question_text(q)))
            accepted_sparql_shapes.add(sparql_shape_signature(sparql))
            last_endpoint = endpoint_used
            write_generated_questions(out_path, cfg, last_endpoint, args.model, new_questions)
            print(f"  [{label}] Accepted: {(extract_question_text(q) or '?')[:80]}", file=sys.stderr)
            log("### Outcome: Accepted\n")
            next_id += 1

    if not new_questions:
        print("No valid endpoint questions generated.", file=sys.stderr)
        sys.exit(1)

    dataset_endpoint = last_endpoint
    if not dataset_endpoint:
        endpoint_cfg = cfg.get("endpoint")
        if isinstance(endpoint_cfg, dict):
            dataset_endpoint = str(endpoint_cfg.get("url") or "")
    write_generated_questions(out_path, cfg, dataset_endpoint, args.model, new_questions)

    print(f"Wrote {len(new_questions)} question(s) to {out_path}", file=sys.stderr)
    print(f"Log file: {log_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
