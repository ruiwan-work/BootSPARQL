#!/usr/bin/env python3
"""
Generate new question–SPARQL pairs from randomly sampled subgraphs of a
*local-KG* dataset, validated by execution with rdflib.

Dataset data lives under ``datasets/<name>/`` and configurations live at
``datasets/<name>.dataset.yml`` (see ``datasets/README.md``). This script handles ``kind: local-kg``
datasets — a local Turtle/RDF knowledge graph that fits in memory. For
``kind: endpoint`` (remote / federated) datasets, subgraph sampling and
local execution do not apply; see ``datasets/README.md``.

Pipeline (local-kg):
1) Load the dataset's KG files into one rdflib Graph (SPARQL enabled).
2) Randomly sample a connected subgraph (BFS) of at most N triples.
3) Send the subgraph (Turtle) + a few random few-shot pairs to the LLM,
   asking for one question + SPARQL.
4) Execute the SPARQL on the graph; keep it only if it returns results.
5) Write the new questions to datasets/<name>/generated/<...>.yml plus a run log.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    _root = Path(__file__).resolve().parent
    load_dotenv(_root / ".env")
except ImportError:
    pass

try:
    import yaml
except ImportError:
    print("Install PyYAML: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

try:
    from rdflib import Graph, URIRef
except ImportError:
    print("Install rdflib: pip install rdflib", file=sys.stderr)
    sys.exit(1)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_MODEL = "openai/gpt-5.4"
ROOT = Path(__file__).resolve().parent
DATASETS_DIRNAME = "datasets"
DATASET_CONFIG_SUFFIX = ".dataset.yml"

SYSTEM_PROMPT = """You are an expert in the Semantic Web, particularly in writing SPARQL queries over RDF knowledge graphs. Your task is to write example natural language questions together with their corresponding SPARQL queries.

Given a subgraph (a subset of triples from a KG), you produce one question–query pair: a natural language question in English and a SPARQL query that answers it when executed on the full graph. You may base the query on a small part of the subgraph (typically 2 to 5 triples)—you do not need to use every triple. Output only valid YAML for one question block; do not wrap it in markdown code fences or add explanation."""


# -----------------------------------------------------------------------------
# Dataset config (datasets/<name>.dataset.yml, with legacy datasets/<name>/dataset.yml support)
# -----------------------------------------------------------------------------
def dataset_config_path(root: Path, dataset_dir: Path) -> Path | None:
    legacy = dataset_dir / "dataset.yml"
    if legacy.exists():
        return legacy
    central = root / DATASETS_DIRNAME / f"{dataset_dir.name}{DATASET_CONFIG_SUFFIX}"
    if central.exists():
        return central
    return None


def resolve_dataset_dir(root: Path, name_or_path: str) -> Path | None:
    """Resolve a dataset reference to its data directory."""
    p = Path(name_or_path).expanduser()
    if p.is_file() and p.name.endswith(DATASET_CONFIG_SUFFIX):
        return p.parent / p.name[: -len(DATASET_CONFIG_SUFFIX)]
    if p.exists() and dataset_config_path(root, p):
        return p
    cand = root / DATASETS_DIRNAME / name_or_path
    if dataset_config_path(root, cand):
        return cand
    return None


def load_dataset_config(dataset_dir: Path) -> dict:
    cfg_path = dataset_config_path(ROOT, dataset_dir)
    if cfg_path is None:
        raise FileNotFoundError(f"No dataset config found for {dataset_dir}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path} must be a YAML mapping")
    return cfg


_RDF_FORMATS = {
    ".ttl": "turtle", ".n3": "n3", ".nt": "nt", ".nq": "nquads",
    ".rdf": "xml", ".owl": "xml", ".xml": "xml", ".jsonld": "json-ld", ".trig": "trig",
}


def load_kg(kg_files: list[Path]) -> Graph:
    """Load one or more RDF files into a single rdflib Graph."""
    g = Graph()
    for f in kg_files:
        fmt = _RDF_FORMATS.get(Path(f).suffix.lower())
        if fmt:
            g.parse(str(f), format=fmt)
        else:
            g.parse(str(f))
    return g


def execute_sparql(graph: Graph, sparql: str):
    """
    Execute SPARQL on the graph. Only SELECT and ASK are supported.
    Returns (success, payload):
    - SELECT: list of binding dicts
    - ASK: {"ask": True|False}
    - error: error message string
    """
    normalized = sparql.strip()
    first_keyword = None
    for line in normalized.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        word = line.upper().split()[0] if line.split() else ""
        if word in ("PREFIX", "BASE"):
            continue
        first_keyword = word
        break
    if first_keyword not in ("SELECT", "ASK"):
        return False, "Only SELECT and ASK queries are supported"
    try:
        result = graph.query(sparql)
        ask_val = getattr(result, "askAnswer", None)
        if ask_val is None:
            ask_val = getattr(result, "ask", None)
        if ask_val is not None:
            return True, {"ask": bool(ask_val)}
        rows = []
        for row in result:
            rows.append(dict(row.asdict()))
        return True, rows
    except Exception as e:
        return False, str(e)


# -----------------------------------------------------------------------------
# Random subgraph sampling (BFS to get a connected subgraph of ~N triples)
# -----------------------------------------------------------------------------
def sample_connected_subgraph(graph: Graph, num_triples: int, rng: random.Random) -> Graph:
    """Sample a connected subgraph with ~num_triples triples via BFS from a random subject."""
    sub = Graph()
    # Deterministic ordering so --seed reproduces the same subgraph (set order is not guaranteed).
    subjects = sorted(set(graph.subjects()), key=str)
    if not subjects:
        return sub
    start = rng.choice(subjects)
    frontier = [start]
    seen = {start}
    added = 0
    target = max(3, num_triples)

    while frontier and added < target:
        s = frontier.pop(0)
        for (s0, p, o) in sorted(graph.triples((s, None, None)), key=lambda t: (str(t[1]), str(t[2]))):
            sub.add((s0, p, o))
            added += 1
            if added >= target:
                break
            if isinstance(o, URIRef) and o not in seen:
                seen.add(o)
                frontier.append(o)
        if added >= target:
            break
    return sub


def subgraph_to_turtle(subgraph: Graph) -> str:
    out = subgraph.serialize(format="turtle")
    return out.decode("utf-8") if isinstance(out, bytes) else out


# -----------------------------------------------------------------------------
# LLM: prompt with subgraph, get question + SPARQL
# -----------------------------------------------------------------------------
def call_openrouter(messages: list[dict], model: str, api_key: str, temperature: float = 0.2) -> str:
    url = f"{OPENROUTER_BASE}/chat/completions"
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 4096}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            out = json.load(resp)
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(e)
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {detail}") from e
    choices = out.get("choices")
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices in response: {json.dumps(out)[:800]}")
    choice = choices[0] if isinstance(choices, list) else choices
    if not isinstance(choice, dict):
        raise RuntimeError(f"OpenRouter choice is not an object: {json.dumps(choice)[:400]}")
    msg = choice.get("message")
    content = (msg.get("content") if isinstance(msg, dict) else None) or ""
    return str(content).strip()


def sample_few_shot_examples_yaml(pool: list, k: int, rng: random.Random) -> str:
    """Pick up to k distinct questions from pool at random; serialize for the user prompt."""
    if not pool or k <= 0:
        examples: list = []
    else:
        n = min(k, len(pool))
        examples = rng.sample(pool, n)
    return yaml.dump({"questions": examples}, default_flow_style=False, allow_unicode=True, sort_keys=False)


def build_subgraph_prompt(subgraph_turtle: str, examples_yaml: str,
                          prefix: str, vocab_ns: str, inst_ns: str) -> str:
    inst_lines = f"\n- Instance namespace: <{inst_ns}>" if inst_ns else ""
    inst_hint = (
        f"\n- Valid SPARQL with PREFIX {prefix}: and full URIs for instances when needed."
        if inst_ns else
        f"\n- Valid SPARQL with PREFIX {prefix}: and full URIs when needed."
    )
    return f"""Given the following **connected subgraph** (in Turtle) from a knowledge graph, write exactly ONE natural language question and its corresponding SPARQL query.

The graph uses:
- PREFIX {prefix}: <{vocab_ns}>{inst_lines}

Subgraph (Turtle):
```
{subgraph_turtle}
```

Task:
- Write one natural language question (English) that the SPARQL query answers.
- Write a SPARQL query that, when run on the **full** KG, returns at least one result. The query should be answerable using data that appears in this subgraph (or the rest of the KG).
- You do **not** need to use all triples in the subgraph. Typically use a handful of triples (e.g. 2 to 5) that form a coherent question.

Requirements:{inst_hint}
- Output ONLY the YAML block below (no markdown fence, no explanation).

Output format:
  - id: 0
    question:
      en: <your natural language question>
    features:
      - SELECT
      - <other features if used: COUNT, ASK, FILTER, ORDER, LIMIT, etc.>
    classes:
      - :<class used, e.g. :Employee>
      - ...
    properties:
      - :<property used, e.g. :memberOf>
      - ...
    query:
      sparql: |
        PREFIX {prefix}: <{vocab_ns}>
        <your SPARQL query>

Examples (question–SPARQL pairs in the same format):
{examples_yaml}
"""


def parse_single_question(text: str) -> dict | None:
    text = re.sub(r"^```\w*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    text = text.strip()
    wrapped = "questions:\n" + text
    try:
        data = yaml.safe_load(wrapped)
        if not isinstance(data, dict):
            return None
        qs = data.get("questions") or []
        if isinstance(qs, dict):
            qs = [qs]
        for q in qs:
            if isinstance(q, dict) and "query" in q and ("question" in q or "en" in q):
                return q
    except yaml.YAMLError:
        pass
    return None


def normalize_question_entry(q: dict, next_id: int) -> dict:
    if "question" not in q or not isinstance(q["question"], dict):
        q["question"] = {"en": q.get("en", "?")}
    qq = q["question"]
    if "en" not in qq or not qq["en"]:
        qq["en"] = str(q.get("question", "?") if isinstance(q.get("question"), str) else "?")
    q["id"] = next_id
    q.setdefault("features", ["SELECT"])
    q.setdefault("classes", [])
    q.setdefault("properties", [])
    if "query" not in q or not isinstance(q["query"], dict):
        raw = q["query"] if isinstance(q.get("query"), str) else q.get("sparql", "")
        q["query"] = {"sparql": raw}
    elif "sparql" not in q["query"]:
        q["query"]["sparql"] = ""
    return q


def infer_used(sparql: str, prefix: str) -> tuple[list[str], list[str]]:
    """Infer classes/properties under the dataset prefix mentioned in the query.

    Heuristic: a name whose first character is uppercase is treated as a class,
    otherwise as a property (matches the common RDF naming convention).
    """
    classes, properties = [], []
    for m in re.finditer(rf"\b{re.escape(prefix)}:([A-Za-z][A-Za-z0-9_]*)\b", sparql):
        name = m.group(1)
        bucket = classes if name[:1].isupper() else properties
        if name not in bucket:
            bucket.append(name)
    return [f":{c}" for c in classes], [f":{p}" for p in properties]


def main():
    parser = argparse.ArgumentParser(description="Generate question–SPARQL pairs from sampled KG subgraphs via LLM + rdflib validation")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name under datasets/, a data dir, or a <name>.dataset.yml config")
    parser.add_argument("--num-questions", type=int, default=50, help="Number of new questions to generate")
    parser.add_argument("--max-num-triples", type=int, default=50, help="Max number of triples in each sampled subgraph")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for subgraph sampling and few-shot example selection")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="OpenRouter model")
    parser.add_argument("--out", type=str, default="", help="Output YAML file (default: datasets/<name>/generated/questions_<name>_generated_<timestamp>.yml)")
    parser.add_argument("--api-key", type=str, default="", help="OpenRouter API key (or .env)")
    parser.add_argument("--num-prompt-examples", type=int, default=5, metavar="K",
                        help="Per LLM call: sample up to K distinct few-shot questions from the dataset's seed questions (0 = none)")
    args = parser.parse_args()
    if args.num_questions < 1:
        print("--num-questions must be at least 1", file=sys.stderr)
        sys.exit(1)
    if args.num_prompt_examples < 0:
        print("--num-prompt-examples must be non-negative", file=sys.stderr)
        sys.exit(1)

    root = Path(__file__).resolve().parent
    dataset_dir = resolve_dataset_dir(root, args.dataset)
    if dataset_dir is None:
        print(f"Dataset not found: '{args.dataset}'. Expected datasets/{args.dataset}.dataset.yml "
              f"and a datasets/{args.dataset}/ data directory, or a compatible path.", file=sys.stderr)
        sys.exit(1)
    cfg = load_dataset_config(dataset_dir)
    name = cfg.get("name") or dataset_dir.name
    kind = cfg.get("kind", "local-kg")
    if kind != "local-kg":
        print(f"Dataset '{name}' has kind '{kind}'. This script only generates over kind: local-kg "
              f"(a local KG sampled and validated with rdflib).\nSee datasets/README.md for remote/federated "
              f"(endpoint) datasets.", file=sys.stderr)
        sys.exit(2)

    prefix = cfg.get("prefix") or "pv"
    vocab_ns = cfg.get("vocab_namespace") or cfg.get("defaultNamespace") or ""
    inst_ns = cfg.get("instance_namespace") or ""
    if not vocab_ns:
        print("Dataset config is missing 'vocab_namespace' (or 'defaultNamespace').", file=sys.stderr)
        sys.exit(1)

    kg_files = [dataset_dir / f for f in (cfg.get("kg_files") or [])]
    missing = [str(f) for f in kg_files if not f.exists()]
    if not kg_files or missing:
        print(f"KG files missing for dataset '{name}': {missing or '(none configured)'}", file=sys.stderr)
        sys.exit(1)

    # 1) Load KG
    print(f"Loading KG for dataset '{name}' with rdflib...", file=sys.stderr)
    graph = load_kg(kg_files)
    total = len(graph)
    print(f"  Loaded {total} triples from {len(kg_files)} file(s).", file=sys.stderr)
    if total == 0:
        print("KG has no triples; cannot sample subgraphs.", file=sys.stderr)
        sys.exit(1)

    # Seed questions: the dataset's own seed_questions.yml (few-shot pool), read-only.
    seed_path = dataset_dir / (cfg.get("seed_questions") or "seed_questions.yml")
    existing: list = []
    if seed_path.exists():
        sdata = yaml.safe_load(seed_path.read_text(encoding="utf-8")) or {}
        raw_questions = sdata.get("questions") if isinstance(sdata, dict) else None
        if isinstance(raw_questions, list):
            existing = [q for q in raw_questions if isinstance(q, dict)]
        elif isinstance(raw_questions, dict):
            existing = [raw_questions]
    if not existing:
        print(f"Warning: no seed questions at {seed_path}; few-shot examples will be empty.", file=sys.stderr)

    api_key = args.api_key or os.environ.get(OPENROUTER_API_KEY_ENV)
    if not api_key:
        print(f"Set {OPENROUTER_API_KEY_ENV} or pass --api-key", file=sys.stderr)
        sys.exit(1)

    gen_dir = dataset_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    log_path = gen_dir / f"generate_questions_log_{timestamp}.md"
    out_path = Path(args.out).expanduser().resolve() if args.out else gen_dir / f"questions_{name}_generated_{timestamp}.yml"

    log_file = open(log_path, "w", encoding="utf-8")
    log_file.write(f"# Generate questions log — {timestamp}\n\n")
    log_file.write(f"- **Dataset:** {name}\n")
    log_file.write(f"- **Target questions:** {args.num_questions}\n")
    log_file.write(f"- **Max subgraph triples:** {args.max_num_triples}\n")
    log_file.write(f"- **Few-shot examples per attempt:** {args.num_prompt_examples}\n")
    log_file.write(f"- **Model:** {args.model}\n")
    log_file.write(f"- **Seed:** {args.seed}\n\n---\n\n")

    rng = random.Random(args.seed)
    new_questions = []
    attempts = 0
    max_attempts = args.num_questions * 4
    target_total = args.num_questions
    next_id = 1

    def log(msg: str) -> None:
        log_file.write(msg + "\n")
        log_file.flush()

    try:
        while len(new_questions) < target_total and attempts < max_attempts:
            attempts += 1
            question_label = f"Question {next_id}/{target_total}"
            sub = sample_connected_subgraph(graph, args.max_num_triples, rng)
            if len(sub) < 3:
                print(f"  [{question_label}] Attempt {attempts}: subgraph size {len(sub)} (too small), resampling...", file=sys.stderr)
                continue
            sub_turtle = subgraph_to_turtle(sub)
            print(f"  [{question_label}] Attempt {attempts} | Subgraph size: {len(sub)} triples | Preparing prompt...", file=sys.stderr)

            examples_yaml = sample_few_shot_examples_yaml(existing, args.num_prompt_examples, rng)
            prompt = build_subgraph_prompt(sub_turtle, examples_yaml, prefix, vocab_ns, inst_ns)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            log(f"## Attempt {attempts} (target question id {next_id})")
            log(f"- Subgraph size: {len(sub)} triples\n")
            log("### User prompt")
            for line in prompt.splitlines():
                log("    " + line)
            log("")

            print(f"  [{question_label}] Asking LLM...", file=sys.stderr)
            try:
                response = call_openrouter(messages, args.model, api_key)
            except Exception as e:
                print(f"  [{question_label}] API error: {e}", file=sys.stderr)
                log("### LLM response\n\n(API error: " + str(e).replace("\n", " ") + ")\n")
                log("### Outcome: Rejected — API error\n")
                continue
            if not (response and response.strip()):
                print(f"  [{question_label}] Empty API response.", file=sys.stderr)
                log("### LLM response\n\n(empty)\n")
                log("### Outcome: Rejected — empty response\n")
                continue

            log("### LLM response")
            for line in response.splitlines():
                log("    " + line)
            log("")

            print(f"  [{question_label}] Parsing response...", file=sys.stderr)
            q = parse_single_question(response)
            if not q:
                print(f"  [{question_label}] Rejected: could not parse question YAML.", file=sys.stderr)
                log("### Outcome: Rejected — could not parse YAML\n")
                continue
            q = normalize_question_entry(q, next_id)
            sparql = q["query"].get("sparql", "").strip()
            if not sparql:
                print(f"  [{question_label}] Rejected: empty SPARQL.", file=sys.stderr)
                log("### Outcome: Rejected — empty SPARQL\n")
                continue

            print(f"  [{question_label}] Validating SPARQL...", file=sys.stderr)
            ok, result = execute_sparql(graph, sparql)
            if not ok:
                print(f"  [{question_label}] Rejected: SPARQL error — {result}", file=sys.stderr)
                log("### Outcome: Rejected — SPARQL error: " + str(result).replace("\n", " ") + "\n")
                continue
            if isinstance(result, dict) and "ask" in result:
                if not result["ask"]:
                    print(f"  [{question_label}] Rejected: ASK query returned false.", file=sys.stderr)
                    log("### Outcome: Rejected — ASK returned false\n")
                    continue
            else:
                if not result:
                    print(f"  [{question_label}] Rejected: SELECT returned no results.", file=sys.stderr)
                    log("### Outcome: Rejected — no results\n")
                    continue

            if not q.get("classes") or not q.get("properties"):
                inc, inp = infer_used(sparql, prefix)
                if not q.get("classes"):
                    q["classes"] = inc
                if not q.get("properties"):
                    q["properties"] = inp

            new_questions.append(q)
            en = (q["question"].get("en") or "?")[:60]
            print(f"  [{question_label}] Accepted. Question id {q['id']}: {en}...", file=sys.stderr)
            log("### Outcome: Accepted")
            log("- **Question (en):** " + (q["question"].get("en") or "?") + "\n")
            next_id += 1
    finally:
        log("\n---\n\n## Summary\n")
        log(f"- Questions generated: {len(new_questions)}")
        log(f"- Output file: `{out_path}`")
        log_file.close()

    if not new_questions:
        print("No valid questions generated.", file=sys.stderr)
        sys.exit(1)

    dataset_meta = {
        "id": cfg.get("id") or cfg.get("source_repo") or name,
        "prefix": prefix,
        "defaultNamespace": vocab_ns,
    }
    out_data = {"dataset": dataset_meta, "questions": new_questions}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# yamllint disable rule:line-length\n---\n")
        yaml.dump(out_data, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)
    print(f"Wrote {len(new_questions)} new question(s) to {out_path}", file=sys.stderr)
    print(f"Log file: {log_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
