"""Service helpers for the local BootSPARQL workbench.

This module is independent from FastAPI so the data-processing functions can be
used by the command-line tools.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS
from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue
from rdflib.term import Variable

from generate_endpoint_questions import (
    ENDPOINT_SYSTEM_PROMPT,
    build_endpoint_prompt,
    build_construct_query,
    endpoint_candidates,
    execute_endpoint_sparql,
    few_shot_examples_yaml,
    format_for_path,
    query_endpoint_json,
    query_endpoint_graph,
    same_endpoint,
    write_generated_questions,
)
from generate_questions import (
    DEFAULT_MODEL,
    OPENROUTER_API_KEY_ENV,
    call_openrouter,
    normalize_question_entry,
    parse_single_question,
    subgraph_to_turtle,
)
from import_examples import infer_used_terms, service_endpoints, sparql_features


ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = "datasets"
DATASET_CONFIG_SUFFIX = ".dataset.yml"
DEFAULT_SCOPE = "default"
VALIDATION_BACKFILL_FILE = "validation_backfill.json"
FINAL_CORPUS_PATH = Path("corpus") / "questions.yml"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
MAX_SEED_ENTITY_OPTIONS = 150
JUDGE_MODEL_ENV = "OPENROUTER_JUDGE_MODEL"
JUDGE_SYSTEM_PROMPT = """You are an expert Semantic Web evaluator.
Judge whether a generated natural-language question and SPARQL query form a
useful, answerable question-SPARQL pair for a scientific knowledge graph.
Return only compact JSON; do not include markdown."""


class DemoError(RuntimeError):
    """Expected demo-service error suitable for showing in the UI."""


class DemoInputError(DemoError):
    """Invalid user-controlled dataset/scope/input value."""


def relative_to_root(path: Path, root: Path = ROOT) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        pass
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def dataset_config_paths(root: Path = ROOT) -> list[Path]:
    return sorted((root / DATASETS_DIR).glob(f"*{DATASET_CONFIG_SUFFIX}"))


def validate_simple_id(value: str, label: str) -> str:
    value = str(value or "").strip()
    if not SAFE_ID_RE.fullmatch(value):
        raise DemoInputError(f"Invalid {label}: {value or '<empty>'}")
    if ".." in value:
        raise DemoInputError(f"Invalid {label}: {value}")
    return value


def dataset_config_index(root: Path = ROOT) -> dict[str, tuple[Path, dict]]:
    out: dict[str, tuple[Path, dict]] = {}
    for cfg_path in dataset_config_paths(root):
        cfg = load_yaml_mapping(cfg_path)
        name = str(cfg.get("name") or cfg_path.name[: -len(DATASET_CONFIG_SUFFIX)]).strip()
        if name:
            out[name] = (cfg_path, cfg)
    return out


def load_yaml_mapping(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise DemoError(f"{path} must contain a YAML mapping")
    return data


def load_dataset_config(root: Path, dataset: str) -> dict:
    dataset = validate_simple_id(dataset, "dataset")
    index = dataset_config_index(root)
    record = index.get(dataset)
    if record is None:
        raise DemoInputError(f"Unknown dataset: {dataset}")
    return record[1]


def dataset_dir(root: Path, dataset: str) -> Path:
    return root / DATASETS_DIR / validate_simple_id(dataset, "dataset")


def configured_endpoint(cfg: dict) -> str:
    endpoint = cfg.get("endpoint")
    if isinstance(endpoint, dict):
        return str(endpoint.get("url") or "").strip()
    return ""


def read_seed_questions(seed_path: Path) -> list[dict]:
    if not seed_path.exists():
        return []
    data = load_yaml_mapping(seed_path)
    questions = data.get("questions")
    if isinstance(questions, list):
        return [q for q in questions if isinstance(q, dict)]
    return []


def question_endpoint_values(entry: dict) -> list[str]:
    values: list[str] = []
    endpoints = entry.get("endpoints")
    if isinstance(endpoints, list):
        values.extend(str(v).strip() for v in endpoints if str(v).strip())
    endpoint = entry.get("endpoint")
    if isinstance(endpoint, str):
        values.extend(part.strip() for part in endpoint.split(";") if part.strip())
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def endpoint_host(endpoint: str) -> str:
    parsed = urllib.parse.urlparse(endpoint)
    return parsed.netloc or endpoint


def endpoint_example_counts(questions: list[dict]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for entry in questions:
        for endpoint in question_endpoint_values(entry):
            counts[endpoint] += 1
    return counts


def example_count_for_endpoint(counts: Counter[str], endpoint: str) -> int:
    if not endpoint:
        return 0
    return sum(count for candidate, count in counts.items() if same_endpoint(candidate, endpoint))


def endpoint_from_manifest(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        data = load_yaml_mapping(path)
    except Exception:
        return ""
    for run in data.get("runs") or []:
        for anchor in run.get("anchors") or []:
            endpoint = str(anchor.get("endpoint_used") or anchor.get("endpoint") or "").strip()
            if endpoint:
                return endpoint
    return ""


def scope_label(scope_id: str) -> str:
    if scope_id == DEFAULT_SCOPE:
        return "Default"
    return scope_id.replace("-", " ").replace("_", " ").title()


def endpoint_scope_label(scope_id: str, endpoint: str, example_count: int = 0) -> str:
    label = "Default endpoint" if scope_id == DEFAULT_SCOPE else scope_label(scope_id)
    details = []
    if endpoint:
        details.append(endpoint_host(endpoint))
    if example_count:
        details.append(f"{example_count} examples")
    return f"{label} ({', '.join(details)})" if details else label


def scope_paths(root: Path, dataset: str, scope: str) -> dict[str, Path]:
    scope = validate_simple_id(scope, "scope")
    data_dir = dataset_dir(root, dataset)
    if scope == DEFAULT_SCOPE:
        bootstrap = data_dir / "kg" / "bootstrap.ttl"
        replay = data_dir / "demo" / "replay.json"
    else:
        bootstrap = data_dir / "kg" / f"bootstrap_{scope}.ttl"
        replay = data_dir / "demo" / f"replay_{scope}.json"
    return {
        "bootstrap": bootstrap,
        "manifest": bootstrap.with_name(f"{bootstrap.stem}_manifest.yml"),
        "replay": replay,
        "generated_dir": data_dir / "generated",
        "seed": data_dir / "seed_questions.yml",
    }


def validate_dataset_scope(root: Path, dataset: str, scope: str = DEFAULT_SCOPE) -> dict:
    cfg = load_dataset_config(root, dataset)
    if cfg.get("kind") != "endpoint":
        raise DemoInputError(f"Dataset is not an endpoint demo dataset: {dataset}")
    scope = validate_simple_id(scope, "scope")
    if scope == DEFAULT_SCOPE:
        return cfg
    known = {row["id"] for row in discover_scopes(root, dataset, cfg)}
    if scope not in known:
        raise DemoInputError(f"Unknown scope for {dataset}: {scope}")
    return cfg


def has_bootstrap_content(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 1


def discover_scopes(root: Path, dataset: str, cfg: dict) -> list[dict]:
    data_dir = dataset_dir(root, dataset)
    scopes: list[dict] = []
    seed_questions = read_seed_questions(data_dir / (cfg.get("seed_questions") or "seed_questions.yml"))
    endpoint_counts = endpoint_example_counts(seed_questions)
    endpoint = configured_endpoint(cfg)
    if endpoint:
        paths = scope_paths(root, dataset, DEFAULT_SCOPE)
        example_count = example_count_for_endpoint(endpoint_counts, endpoint)
        scopes.append({
            "id": DEFAULT_SCOPE,
            "label": endpoint_scope_label(DEFAULT_SCOPE, endpoint, example_count),
            "endpoint": endpoint,
            "endpoint_host": endpoint_host(endpoint),
            "example_count": example_count,
            "bootstrap_kg": relative_to_root(paths["bootstrap"], root),
            "replay": relative_to_root(paths["replay"], root),
            "has_bootstrap_kg": has_bootstrap_content(paths["bootstrap"]),
            "has_replay": paths["replay"].exists(),
        })

    kg_dir = data_dir / "kg"
    for bootstrap in sorted(kg_dir.glob("bootstrap_*.ttl")) if kg_dir.exists() else []:
        scope = bootstrap.stem.removeprefix("bootstrap_")
        paths = scope_paths(root, dataset, scope)
        scope_endpoint = endpoint_from_manifest(paths["manifest"])
        example_count = example_count_for_endpoint(endpoint_counts, scope_endpoint)
        scopes.append({
            "id": scope,
            "label": endpoint_scope_label(scope, scope_endpoint, example_count),
            "endpoint": scope_endpoint,
            "endpoint_host": endpoint_host(scope_endpoint),
            "example_count": example_count,
            "bootstrap_kg": relative_to_root(bootstrap, root),
            "replay": relative_to_root(paths["replay"], root),
            "has_bootstrap_kg": has_bootstrap_content(bootstrap),
            "has_replay": paths["replay"].exists(),
        })

    return scopes


def discover_datasets(root: Path = ROOT) -> list[dict]:
    datasets: list[dict] = []
    for cfg_path in dataset_config_paths(root):
        cfg = load_yaml_mapping(cfg_path)
        if cfg.get("kind") != "endpoint":
            continue
        name = str(cfg.get("name") or cfg_path.name[: -len(DATASET_CONFIG_SUFFIX)])
        data_dir = dataset_dir(root, name)
        seed = data_dir / (cfg.get("seed_questions") or "seed_questions.yml")
        generated_dir = data_dir / "generated"
        generated_files = sorted(generated_dir.glob("*generated*.yml")) if generated_dir.exists() else []
        corpus = root / FINAL_CORPUS_PATH
        if corpus.exists():
            generated_files.append(corpus)
        scopes = discover_scopes(root, name, cfg)
        datasets.append({
            "name": name,
            "description": cfg.get("description") or name,
            "domain": cfg.get("domain") or "",
            "kind": cfg.get("kind"),
            "endpoint": configured_endpoint(cfg),
            "config": relative_to_root(cfg_path, root),
            "data_dir": relative_to_root(data_dir, root),
            "has_data_dir": data_dir.exists(),
            "has_seed_questions": seed.exists(),
            "generated_files": [relative_to_root(p, root) for p in generated_files],
            "scopes": scopes,
        })
    return datasets


def load_graph(path: Path) -> Graph:
    graph = Graph()
    if path.exists():
        graph.parse(str(path), format=format_for_path(path))
    return graph


def term_kind(term: Any) -> str:
    if isinstance(term, URIRef):
        return "resource"
    if isinstance(term, BNode):
        return "blank"
    if isinstance(term, Literal):
        return "literal"
    return "value"


def graph_term_id(term: Any) -> str:
    """Return a stable node ID that preserves the full RDF-term identity."""
    if isinstance(term, Literal):
        identity = {
            "datatype": str(term.datatype or ""),
            "language": str(term.language or ""),
            "value": str(term),
        }
        return "literal:" + json.dumps(
            identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
    if isinstance(term, BNode):
        return f"blank:{term}"
    return str(term)


def compact_term(term: Any, graph: Graph | None = None) -> str:
    text = str(term)
    if isinstance(term, Literal):
        return text if len(text) <= 70 else text[:67] + "..."
    if isinstance(term, BNode):
        return f"_:{text}"
    if graph is not None:
        try:
            return graph.namespace_manager.normalizeUri(term)
        except Exception:
            pass
    if "#" in text:
        return text.rsplit("#", 1)[1]
    return text.rstrip("/").rsplit("/", 1)[-1] or text


def label_map(graph: Graph) -> dict[str, str]:
    labels: dict[str, str] = {}
    for subject, label in graph.subject_objects(RDFS.label):
        labels[str(subject)] = str(label)
    return labels


def node_label(term: Any, graph: Graph, labels: dict[str, str]) -> str:
    return labels.get(str(term)) or compact_term(term, graph)


def class_records_for_graph(graph: Graph, labels: dict[str, str]) -> dict[str, list[dict]]:
    records: dict[str, dict[str, dict]] = {}
    for subject, obj in graph.subject_objects(RDF.type):
        if not isinstance(obj, URIRef):
            continue
        subject_key = str(subject)
        class_key = str(obj)
        by_class = records.setdefault(subject_key, {})
        by_class[class_key] = {
            "iri": class_key,
            "label": node_label(obj, graph, labels),
        }
    return {
        subject: sorted(classes.values(), key=lambda item: (item["label"], item["iri"]))
        for subject, classes in records.items()
    }


def inferred_entity_classes(iri: str) -> list[dict]:
    if "qudt.org/vocab/unit" in iri:
        return [{
            "iri": "urn:demo:entity-category:unit",
            "label": "Unit entity",
            "inferred": True,
            "source": "IRI namespace",
        }]
    local = iri.rstrip("/#").rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    if not local:
        return []
    if re.fullmatch(r"Q\d+", local):
        key = "reference"
        label = "Reference entity"
    else:
        prefix = re.split(r"[-_:]", local, maxsplit=1)[0]
        clean = re.sub(r"[^A-Za-z0-9]+", " ", prefix).strip()
        if len(clean) < 3:
            return []
        key = clean.lower().replace(" ", "-")
        label = f"{clean.title()} entity"
    return [{
        "iri": f"urn:demo:entity-category:{key}",
        "label": label,
        "inferred": True,
        "source": "IRI local-name prefix",
    }]


def add_node(nodes: dict[str, dict], term: Any, graph: Graph, labels: dict[str, str]) -> dict:
    node_id = graph_term_id(term)
    node = nodes.get(node_id)
    if node is None:
        node = {
            "id": node_id,
            "label": node_label(term, graph, labels),
            "kind": term_kind(term),
            "iri": str(term) if isinstance(term, URIRef) else "",
            "degree": 0,
        }
        nodes[node_id] = node
    return node


def graph_to_payload(graph: Graph, max_edges: int = 120) -> dict:
    labels = label_map(graph)
    class_records = class_records_for_graph(graph, labels)
    triples = sorted(graph, key=lambda t: (str(t[0]), str(t[1]), str(t[2])))
    selected = triples[:max_edges]
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    predicate_counts: dict[str, int] = {}
    classes: set[str] = {
        cls["iri"]
        for class_list in class_records.values()
        for cls in class_list
        if cls.get("iri")
    }

    for idx, (subject, predicate, obj) in enumerate(selected, start=1):
        source = add_node(nodes, subject, graph, labels)
        target = add_node(nodes, obj, graph, labels)
        source["degree"] += 1
        target["degree"] += 1
        predicate_label = compact_term(predicate, graph)
        predicate_counts[predicate_label] = predicate_counts.get(predicate_label, 0) + 1
        if predicate == RDF.type and isinstance(obj, URIRef):
            classes.add(compact_term(obj, graph))
        edges.append({
            "id": f"e{idx}",
            "source": source["id"],
            "target": target["id"],
            "predicate": str(predicate),
            "label": predicate_label,
        })

    for node in nodes.values():
        node["classes"] = class_records.get(node["iri"], []) or inferred_entity_classes(node["iri"])

    resource_degrees: Counter[str] = Counter()
    resource_terms: dict[str, URIRef] = {}
    for subject, _predicate, obj in triples:
        for term in (subject, obj):
            if isinstance(term, URIRef) and str(term).startswith("http"):
                iri = str(term)
                resource_degrees[iri] += 1
                resource_terms[iri] = term

    seed_entities = [
        {
            "iri": iri,
            "label": node_label(resource_terms[iri], graph, labels),
            "degree": degree,
            "classes": class_records.get(iri, []) or inferred_entity_classes(iri),
        }
        for iri, degree in resource_degrees.items()
    ]
    seed_entities.sort(key=lambda n: (-int(n["degree"]), n["label"]))
    visible_seed_entities = seed_entities[:MAX_SEED_ENTITY_OPTIONS]
    seed_classes = seed_class_facets(seed_entities)

    return {
        "stats": {
            "triples": len(graph),
            "shown_edges": len(edges),
            "nodes": len(nodes),
            "resources": sum(1 for n in nodes.values() if n["kind"] == "resource"),
            "literals": sum(1 for n in nodes.values() if n["kind"] == "literal"),
            "predicates": len(predicate_counts),
            "classes": len(classes),
        },
        "nodes": sorted(nodes.values(), key=lambda n: (-int(n["degree"]), n["label"])),
        "edges": edges,
        "triples": [
            {
                "subject": compact_term(s, graph),
                "predicate": compact_term(p, graph),
                "object": compact_term(o, graph),
                "subject_iri": str(s),
                "predicate_iri": str(p),
                "object_value": str(o),
            }
            for s, p, o in selected
        ],
        "seed_entities": visible_seed_entities,
        "seed_classes": seed_classes,
        "predicate_counts": sorted(
            [{"label": k, "count": v} for k, v in predicate_counts.items()],
            key=lambda row: (-row["count"], row["label"]),
        ),
    }


def seed_class_facets(seed_entities: list[dict]) -> list[dict]:
    facets: dict[str, dict] = {}
    for seed in seed_entities:
        for cls in seed.get("classes") or []:
            iri = str(cls.get("iri") or "")
            if not iri:
                continue
            facet = facets.setdefault(iri, {
                "iri": iri,
                "label": str(cls.get("label") or iri),
                "count": 0,
                "example_seed_iris": [],
            })
            facet["count"] += 1
            if len(facet["example_seed_iris"]) < 5:
                facet["example_seed_iris"].append(seed["iri"])
    return sorted(
        facets.values(),
        key=lambda row: (-int(row["count"]), row["label"], row["iri"]),
    )


def generated_files(root: Path, dataset: str) -> list[Path]:
    gen_dir = dataset_dir(root, dataset) / "generated"
    files = (
        sorted(gen_dir.glob("*.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
        if gen_dir.exists()
        else []
    )
    corpus = root / FINAL_CORPUS_PATH
    if corpus.exists():
        files.append(corpus)
    return files


def extract_question_text(entry: dict) -> str:
    question = entry.get("question")
    if isinstance(question, dict):
        return str(question.get("en") or "").strip()
    return str(question or "").strip()


def extract_sparql(entry: dict) -> str:
    query = entry.get("query")
    if isinstance(query, dict):
        return str(query.get("sparql") or "").strip()
    return str(query or entry.get("sparql") or "").strip()


QUESTION_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]+")


def question_tokens(text: str) -> set[str]:
    stopwords = {
        "about", "after", "all", "and", "are", "can", "does", "for", "from",
        "has", "have", "how", "into", "its", "many", "much", "the", "their",
        "there", "this", "that", "what", "when", "where", "which", "with",
    }
    return {
        token.lower()
        for token in QUESTION_TOKEN_RE.findall(text or "")
        if len(token) > 2 and token.lower() not in stopwords
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def sparql_iris(sparql: str) -> set[str]:
    text = sparql or ""
    body = "\n".join(
        line for line in text.splitlines()
        if not re.match(r"^\s*PREFIX\s+[A-Za-z][\w-]*:\s*<[^>]+>", line, flags=re.I)
    )
    iris: set[str] = set(re.findall(r"<([^>\s]+)>", body))
    prefixes: dict[str, str] = {}
    for match in re.finditer(r"^\s*PREFIX\s+([A-Za-z][\w-]*):\s*<([^>]+)>", text, flags=re.I | re.M):
        prefixes[match.group(1)] = match.group(2)
    for match in re.finditer(r"(^|[^\w-])([A-Za-z][\w-]*):([A-Za-z_][\w.-]*)", body):
        namespace = prefixes.get(match.group(2))
        if namespace:
            iris.add(f"{namespace}{match.group(3)}")
    return iris


def sparql_for_rdflib(sparql: str) -> str:
    """Normalize duplicate namespace aliases that RDFLib otherwise drops."""
    declarations = list(re.finditer(
        r"(?im)^\s*PREFIX\s+([A-Za-z][\w-]*):\s*<([^>]+)>\s*$",
        sparql or "",
    ))
    canonical_by_namespace: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    for declaration in declarations:
        alias, namespace = declaration.group(1), declaration.group(2)
        canonical = canonical_by_namespace.setdefault(namespace, alias)
        if alias != canonical:
            duplicates.append((alias, canonical))

    normalized = sparql or ""
    for duplicate, canonical in duplicates:
        normalized = re.sub(
            rf"(?im)^\s*PREFIX\s+{re.escape(duplicate)}:\s*<[^>]+>\s*(?:\r?\n|$)",
            "",
            normalized,
        )
        normalized = re.sub(
            rf"(?<![A-Za-z0-9_-]){re.escape(duplicate)}:",
            f"{canonical}:",
            normalized,
        )
    return normalized


def sparql_bgp_groups(sparql: str) -> list[list[tuple[Any, Any, Any]]]:
    if not (sparql or "").strip():
        return []
    algebra = translateQuery(parseQuery(sparql_for_rdflib(sparql))).algebra
    groups: list[list[tuple[Any, Any, Any]]] = []

    def visit(value: Any) -> None:
        if isinstance(value, CompValue):
            if value.name == "BGP":
                patterns = list(value.get("triples") or [])
                if patterns:
                    groups.append(patterns)
            for child in value.values():
                visit(child)
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple, set)):
            for child in value:
                visit(child)

    visit(algebra)
    unique_groups: list[list[tuple[Any, Any, Any]]] = []
    seen_groups: set[tuple[tuple[str, str, str], ...]] = set()
    for group in groups:
        unique_group: list[tuple[Any, Any, Any]] = []
        seen_patterns: set[tuple[str, str, str]] = set()
        for subject, predicate, obj in group:
            key = (str(subject), str(predicate), str(obj))
            if key in seen_patterns:
                continue
            seen_patterns.add(key)
            unique_group.append((subject, predicate, obj))
        group_key = tuple(sorted(seen_patterns))
        if unique_group and group_key not in seen_groups:
            seen_groups.add(group_key)
            unique_groups.append(unique_group)
    return unique_groups


def sparql_triple_patterns(sparql: str) -> list[tuple[Any, Any, Any]]:
    unique: list[tuple[Any, Any, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for group in sparql_bgp_groups(sparql):
        for subject, predicate, obj in group:
            key = (str(subject), str(predicate), str(obj))
            if key in seen:
                continue
            seen.add(key)
            unique.append((subject, predicate, obj))
    return unique


def sparql_values_bindings(sparql: str) -> list[dict[str, Any]]:
    """Extract constant bindings introduced by SPARQL VALUES clauses."""
    if not (sparql or "").strip():
        return []
    algebra = translateQuery(parseQuery(sparql_for_rdflib(sparql))).algebra
    tables: list[list[dict[str, Any]]] = []

    def visit(value: Any) -> None:
        if isinstance(value, CompValue):
            if value.name == "values":
                table: list[dict[str, Any]] = []
                for row in value.get("res") or []:
                    if not isinstance(row, dict):
                        continue
                    table.append({
                        str(variable): term
                        for variable, term in row.items()
                        if term is not None
                    })
                if table:
                    tables.append(table)
            for child in value.values():
                visit(child)
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple, set)):
            for child in value:
                visit(child)

    visit(algebra)
    combined: list[dict[str, Any]] = [{}]
    for table in tables:
        merged_rows: list[dict[str, Any]] = []
        for left in combined:
            for right in table:
                if any(name in left and left[name] != term for name, term in right.items()):
                    continue
                merged_rows.append({**left, **right})
        combined = merged_rows
    return combined if tables else []


def sparql_outer_group(sparql: str) -> tuple[str, str, str]:
    """Return the query prologue, dataset clauses, and outer graph pattern."""
    text = sparql or ""
    form_match = re.search(
        r"(?im)^\s*(SELECT|ASK|CONSTRUCT|DESCRIBE)\b",
        text,
    )
    if not form_match:
        raise DemoError("The SPARQL query form could not be located")

    where_match = re.search(r"\bWHERE\b", text[form_match.end():], flags=re.I)
    search_start = form_match.end()
    if where_match:
        search_start += where_match.end()
    group_start = text.find("{", search_start)
    if group_start < 0:
        raise DemoError("The SPARQL query does not contain an outer graph pattern")

    depth = 0
    quote = ""
    triple_quote = False
    escaped = False
    in_iri = False
    in_comment = False
    group_end = -1
    index = group_start
    while index < len(text):
        char = text[index]
        if in_comment:
            if char in "\r\n":
                in_comment = False
            index += 1
            continue
        if in_iri:
            if char == ">":
                in_iri = False
            index += 1
            continue
        if quote:
            if escaped:
                escaped = False
                index += 1
                continue
            if char == "\\":
                escaped = True
                index += 1
                continue
            if triple_quote and text.startswith(quote * 3, index):
                quote = ""
                triple_quote = False
                index += 3
                continue
            if not triple_quote and char == quote:
                quote = ""
            index += 1
            continue
        if char == "#":
            in_comment = True
        elif char == "<":
            in_iri = True
        elif char in {"'", '"'}:
            quote = char
            triple_quote = text.startswith(char * 3, index)
            if triple_quote:
                index += 3
                continue
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                group_end = index + 1
                break
        index += 1

    if group_end < 0:
        raise DemoError("The SPARQL outer graph pattern is not balanced")

    prologue = text[:form_match.start()].strip()
    query_header = text[form_match.end():group_start]
    dataset_clauses = "\n".join(
        match.group(0).strip()
        for match in re.finditer(r"\bFROM\s+(?:NAMED\s+)?<[^>]+>", query_header, flags=re.I)
    )
    return prologue, dataset_clauses, text[group_start:group_end]


def sparql_binding_values_clause(outer_group: str, bindings: list[dict] | None,
                                 row_limit: int) -> str:
    """Create VALUES constraints for returned variables used in the graph pattern."""
    rows = [row for row in (bindings or [])[:row_limit] if isinstance(row, dict)]
    names = sorted({str(name) for row in rows for name in row})
    names = [
        name for name in names
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", name)
        and re.search(rf"[?$]{re.escape(name)}(?![A-Za-z0-9_-])", outer_group)
    ]
    if not names:
        return ""

    value_rows: list[str] = []
    for row in rows:
        values: list[str] = []
        for name in names:
            term = binding_term(row.get(name))
            values.append("UNDEF" if term is None or isinstance(term, BNode) else term.n3())
        value_rows.append(f"  ({' '.join(values)})")
    if not value_rows:
        return ""
    variables = " ".join(f"?{name}" for name in names)
    return f"VALUES ({variables}) {{\n" + "\n".join(value_rows) + "\n}"


def sparql_witness_query(sparql: str, row_limit: int = 10,
                         answer_bindings: list[dict] | None = None) -> str:
    """Build a bounded SELECT * query that exposes hidden pattern variables."""
    prologue, dataset_clauses, outer_group = sparql_outer_group(sparql)
    values_clause = sparql_binding_values_clause(outer_group, answer_bindings, row_limit)
    if values_clause:
        outer_group = "{\n" + values_clause + "\n" + outer_group[1:-1].strip() + "\n}"
    parts = [part for part in (prologue, "SELECT *", dataset_clauses, f"WHERE {outer_group}") if part]
    parts.append(f"LIMIT {max(1, int(row_limit))}")
    return "\n".join(parts)


def query_sparql_witness(endpoint: str, sparql: str, timeout: int = 30,
                         row_limit: int = 10,
                         answer_bindings: list[dict] | None = None) -> dict:
    """Execute a bounded witness query for concrete query-subgraph rendering."""
    query = sparql_witness_query(
        sparql, row_limit=row_limit, answer_bindings=answer_bindings,
    )
    payload, endpoint_used = query_endpoint_json(endpoint, query, timeout)
    results = payload.get("results") if isinstance(payload, dict) else None
    bindings = results.get("bindings") if isinstance(results, dict) else None
    if not isinstance(bindings, list):
        raise DemoError("The endpoint witness query did not return SPARQL result bindings")
    return {
        "endpoint": endpoint_used,
        "query": query,
        "bindings": [row for row in bindings[:row_limit] if isinstance(row, dict)],
    }


def binding_term(value: Any) -> Any | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        text = str(value)
        return URIRef(text) if text.startswith(("http://", "https://")) else Literal(value)
    text = str(value.get("value") or "")
    if not text:
        return None
    kind = str(value.get("type") or "literal").lower()
    if kind == "uri":
        return URIRef(text)
    if kind == "bnode":
        return BNode(text)
    language = value.get("xml:lang") or value.get("lang")
    datatype = value.get("datatype")
    if language:
        return Literal(text, lang=str(language))
    if datatype:
        return Literal(text, datatype=URIRef(str(datatype)))
    return Literal(text)


def matched_graph_node(term: Any, graph: Graph, labels: dict[str, str], answer: bool = False,
                       local_evidence: bool = False) -> dict:
    if isinstance(term, Literal):
        return {
            "id": graph_term_id(term),
            "label": node_label(term, graph, labels),
            "kind": "literal",
            "iri": "",
            "degree": 0,
            "query_entity": True,
            "answer_entity": answer,
            "local_kg_evidence": local_evidence,
        }
    if isinstance(term, BNode):
        return {
            "id": graph_term_id(term),
            "label": f"_:{term}",
            "kind": "blank",
            "iri": "",
            "degree": 0,
            "query_entity": True,
            "answer_entity": answer,
            "local_kg_evidence": local_evidence,
        }
    return {
        "id": str(term),
        "label": node_label(term, graph, labels),
        "kind": "resource",
        "iri": str(term) if isinstance(term, URIRef) else "",
        "degree": 0,
        "query_entity": True,
        "answer_entity": answer,
        "local_kg_evidence": local_evidence,
    }


def concrete_pattern_supported(pattern: tuple[Any, Any, Any]) -> bool:
    subject, predicate, obj = pattern
    return (
        isinstance(subject, (URIRef, BNode, Variable))
        and isinstance(predicate, (URIRef, Variable))
        and isinstance(obj, (URIRef, BNode, Literal, Variable))
    )


def match_pattern_solutions(graph: Graph, patterns: list[tuple[Any, Any, Any]],
                            initial_binding: dict[str, Any] | None = None,
                            max_solutions: int = 10) -> list[list[tuple[Any, Any, Any]]]:
    """Return concrete KG triples that jointly satisfy basic triple patterns."""
    solutions: list[list[tuple[Any, Any, Any]]] = []
    seen_solutions: set[tuple[tuple[str, str, str], ...]] = set()

    def concrete_term(term: Any, binding: dict[str, Any]) -> Any | None:
        if isinstance(term, Variable):
            return binding.get(str(term))
        return term

    def pattern_score(pattern: tuple[Any, Any, Any], binding: dict[str, Any]) -> int:
        score = 0
        for term in pattern:
            if not isinstance(term, Variable) or str(term) in binding:
                score += 1
        return score

    def extend_binding(pattern: tuple[Any, Any, Any], triple: tuple[Any, Any, Any],
                       binding: dict[str, Any]) -> dict[str, Any] | None:
        extended = dict(binding)
        for pattern_term, concrete in zip(pattern, triple):
            if not isinstance(pattern_term, Variable):
                if pattern_term != concrete:
                    return None
                continue
            name = str(pattern_term)
            if name in extended and extended[name] != concrete:
                return None
            extended[name] = concrete
        return extended

    def search(binding: dict[str, Any], remaining: list[tuple[Any, Any, Any]],
               matched: list[tuple[Any, Any, Any]]) -> None:
        if len(solutions) >= max_solutions:
            return
        if not remaining:
            key = tuple(sorted((str(s), str(p), str(o)) for s, p, o in matched))
            if key not in seen_solutions:
                seen_solutions.add(key)
                solutions.append(list(matched))
            return

        pattern_index = max(
            range(len(remaining)),
            key=lambda index: pattern_score(remaining[index], binding),
        )
        pattern = remaining[pattern_index]
        rest = remaining[:pattern_index] + remaining[pattern_index + 1:]
        lookup = tuple(concrete_term(term, binding) for term in pattern)
        for triple in graph.triples(lookup):
            extended = extend_binding(pattern, triple, binding)
            if extended is not None:
                search(extended, rest, matched + [triple])
            if len(solutions) >= max_solutions:
                break

    if patterns:
        search(dict(initial_binding or {}), patterns, [])
    return solutions


def sparql_matched_subgraph(graph: Graph, sparql: str, bindings: list[dict] | None = None,
                            witness_bindings: list[dict] | None = None,
                            max_bindings: int = 10, max_edges: int = 80,
                            max_solutions: int = 10) -> dict:
    """Materialize concrete KG triples satisfying a query's triple patterns."""
    try:
        groups = sparql_bgp_groups(sparql)
        patterns = sparql_triple_patterns(sparql)
        query_binding_rows = sparql_values_bindings(sparql)
    except Exception as exc:
        return {
            "nodes": [],
            "edges": [],
            "triple_patterns": 0,
            "matched_triples": 0,
            "solution_count": 0,
            "binding_rows_available": len(bindings or []),
            "binding_rows_used": 0,
            "witness_binding_rows_available": len(witness_bindings or []),
            "parse_error": str(exc),
            "query_constraint_rows": 0,
            "message": "The SPARQL query could not be parsed, so no KG triples can be shown.",
        }

    rows = [row for row in (bindings or []) if isinstance(row, dict)]
    witness_rows = [row for row in (witness_bindings or []) if isinstance(row, dict)]

    def normalize_rows(source_rows: list[dict]) -> list[dict[str, Any]]:
        return [
            {
                str(name): term
                for name, value in row.items()
                if (term := binding_term(value)) is not None
            }
            for row in source_rows[:max_bindings]
        ]

    normalized_rows = normalize_rows(rows)
    normalized_witness_rows = normalize_rows(witness_rows)

    supported_patterns = [pattern for pattern in patterns if concrete_pattern_supported(pattern)]
    supported_groups = [
        [pattern for pattern in group if concrete_pattern_supported(pattern)]
        for group in groups
    ]
    supported_groups = [group for group in supported_groups if group]
    unsupported_count = len(patterns) - len(supported_patterns)

    if not patterns:
        return {
            "nodes": [],
            "edges": [],
            "triple_patterns": 0,
            "matched_triples": 0,
            "solution_count": 0,
            "binding_rows_available": len(rows),
            "binding_rows_used": 0,
            "witness_binding_rows_available": len(witness_rows),
            "parse_error": "",
            "unsupported_patterns": 0,
            "query_constraint_rows": len(query_binding_rows),
            "match_mode": "none",
            "message": "No basic triple patterns were found in this SPARQL query.",
        }

    candidate_rows: list[dict[str, Any]] = []
    query_constraints = query_binding_rows[:max_bindings] or [{}]
    materialization_rows = normalized_witness_rows or normalized_rows
    if materialization_rows:
        for materialization_row in materialization_rows:
            for query_row in query_constraints:
                if any(
                    name in materialization_row and materialization_row[name] != term
                    for name, term in query_row.items()
                ):
                    continue
                candidate_rows.append({**query_row, **materialization_row})
    else:
        candidate_rows = list(query_constraints)

    def find_solutions(candidates: list[dict[str, Any]]) -> tuple[list[list[tuple[Any, Any, Any]]], str]:
        found: list[list[tuple[Any, Any, Any]]] = []
        for row in candidates:
            remaining_capacity = max_solutions - len(found)
            if remaining_capacity <= 0:
                break
            row_solutions = match_pattern_solutions(
                graph, supported_patterns, row, max_solutions=remaining_capacity,
            )
            if row_solutions:
                found.extend(row_solutions)
        if found:
            return found, "all_query_patterns"

        if len(supported_groups) <= 1:
            return [], "all_query_patterns"
        for row in candidates:
            for group in supported_groups:
                remaining_capacity = max_solutions - len(found)
                if remaining_capacity <= 0:
                    break
                group_solutions = match_pattern_solutions(
                    graph, group, row, max_solutions=remaining_capacity,
                )
                if group_solutions:
                    found.extend(group_solutions)
            if len(found) >= max_solutions:
                break
        return found, "query_pattern_groups"

    solutions, match_mode = find_solutions(candidate_rows)
    if normalized_witness_rows:
        binding_mode = "stored_endpoint_witness_rows"
    elif normalized_rows:
        binding_mode = "stored_validation_rows"
    elif query_binding_rows:
        binding_mode = "query_constraints"
    else:
        binding_mode = "local_kg_only"

    concrete_triples: list[tuple[Any, Any, Any]] = []
    seen_triples: set[tuple[Any, Any, Any]] = set()
    triple_sources: dict[tuple[Any, Any, Any], set[str]] = {}

    def add_concrete_triple(triple: tuple[Any, Any, Any], source: str) -> None:
        triple_sources.setdefault(triple, set()).add(source)
        if triple in seen_triples or len(concrete_triples) >= max_edges:
            return
        seen_triples.add(triple)
        concrete_triples.append(triple)

    for solution in solutions:
        for triple in solution:
            add_concrete_triple(triple, "local_cache")
            if len(concrete_triples) >= max_edges:
                break
        if len(concrete_triples) >= max_edges:
            break

    for binding in candidate_rows:
        for pattern in supported_patterns:
            resolved = tuple(
                binding.get(str(term)) if isinstance(term, Variable) else term
                for term in pattern
            )
            if (
                any(term is None for term in resolved)
                or not isinstance(resolved[0], (URIRef, BNode))
                or not isinstance(resolved[1], URIRef)
                or not isinstance(resolved[2], (URIRef, BNode, Literal))
            ):
                continue
            triple = (resolved[0], resolved[1], resolved[2])
            add_concrete_triple(
                triple,
                "local_cache" if triple in graph else (
                    "stored_endpoint_witness" if normalized_witness_rows else "stored_endpoint_result"
                ),
            )

    answer_terms = {
        term
        for row in normalized_rows
        for term in row.values()
    }
    concrete_terms = {
        term
        for triple in concrete_triples
        for term in (triple[0], triple[2])
    }
    used_row_indices = {
        row_index
        for row_index, row in enumerate(normalized_rows)
        if any(term in concrete_terms for term in row.values())
    }

    cached_triples = sum(1 for triple in concrete_triples if triple in graph)
    endpoint_result_triples = len(concrete_triples) - cached_triples
    local_terms = {
        term
        for triple in concrete_triples
        if triple in graph
        for term in (triple[0], triple[2])
    }

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    labels = label_map(graph)
    for subject, predicate, obj in concrete_triples:
        if predicate == RDFS.label and isinstance(obj, Literal):
            labels.setdefault(str(subject), str(obj))

    def add_term(term: Any) -> dict:
        candidate = matched_graph_node(
            term, graph, labels,
            answer=term in answer_terms,
            local_evidence=term in local_terms,
        )
        node = nodes.get(candidate["id"])
        if node is None:
            node = candidate
            nodes[node["id"]] = node
        elif term in answer_terms:
            node["answer_entity"] = True
        if term in local_terms:
            node["local_kg_evidence"] = True
        return node

    for subject, predicate, obj in concrete_triples:
        source = add_term(subject)
        target = add_term(obj)
        source["degree"] += 1
        target["degree"] += 1
        edges.append({
            "id": f"query-edge-{len(edges) + 1}",
            "source": source["id"],
            "target": target["id"],
            "predicate": str(predicate),
            "label": compact_term(predicate, graph),
            "query_edge": True,
            "local_kg_evidence": (subject, predicate, obj) in graph,
            "evidence_source": sorted(triple_sources.get((subject, predicate, obj), set())),
        })

    if edges:
        if endpoint_result_triples:
            message = (
                f"Showing {len(edges)} concrete triples matched by this query: "
                f"{cached_triples} in the local cache and {endpoint_result_triples} "
                "reconstructed from stored endpoint witness rows."
            )
        else:
            message = f"Showing {len(edges)} concrete triples from the local KG cache that match this query."
        if unsupported_count:
            message += f" {unsupported_count} non-basic path pattern(s) could not be materialized."
    elif unsupported_count == len(patterns):
        message = "This query uses property-path patterns that cannot be materialized as individual cached triples."
    elif normalized_rows:
        message = (
            "No concrete cached triples were found for the stored endpoint answer rows. "
            "The query may be valid, but its matching triples are not present in the local KG cache."
        )
    else:
        message = "No concrete triples matching this query's triple patterns were found in the local KG cache."

    return {
        "nodes": sorted(nodes.values(), key=lambda node: (-int(node["degree"]), node["label"])),
        "edges": edges,
        "triple_patterns": len(patterns),
        "matched_triples": len(edges),
        "cached_triples": cached_triples,
        "endpoint_result_triples": endpoint_result_triples,
        "solution_count": len(solutions),
        "binding_rows_available": len(rows),
        "binding_rows_used": len(used_row_indices),
        "witness_binding_rows_available": len(witness_rows),
        "parse_error": "",
        "unsupported_patterns": unsupported_count,
        "query_constraint_rows": len(query_binding_rows),
        "match_mode": match_mode,
        "binding_mode": binding_mode,
        "message": message,
    }


def sparql_shape_metrics(sparql: str, features: list[str] | None = None) -> dict:
    text = sparql or ""
    upper = text.upper()
    keyword_features = sorted({
        keyword
        for keyword in ["SELECT", "ASK", "COUNT", "FILTER", "OPTIONAL", "UNION", "SERVICE", "GROUP BY", "ORDER BY", "LIMIT"]
        if keyword in upper
    })
    declared_features = [str(feature) for feature in (features or []) if str(feature)]
    triple_pattern_count = len([
        line for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#") and re.search(r"[\w?>)]\s+[\w:<][^.;{]*\s+[\w?<\"']", line)
    ])
    complexity_points = triple_pattern_count + sum(1 for feature in keyword_features if feature not in {"SELECT", "LIMIT"})
    if complexity_points >= 7:
        complexity = "rich"
    elif complexity_points >= 3:
        complexity = "moderate"
    else:
        complexity = "simple"
    return {
        "features": sorted(set(declared_features + keyword_features)),
        "triple_pattern_count": triple_pattern_count,
        "complexity": complexity,
    }


def naturalness_metrics(question: str, sparql: str = "") -> dict:
    text = (question or "").strip()
    lower = text.lower()
    tokens = QUESTION_TOKEN_RE.findall(text)
    score = 100
    issues: list[str] = []
    if not text:
        return {"score": 0, "label": "missing question", "issues": ["No generated question text was stored."]}
    if len(tokens) < 5:
        score -= 25
        issues.append("Very short question.")
    if len(tokens) > 32:
        score -= 15
        issues.append("Longer than a typical human demo question.")
    if not text.endswith("?"):
        score -= 15
        issues.append("Does not end as a question.")
    if not re.match(r"^(what|which|who|where|when|why|how|does|do|is|are|can|list|find|show)\b", lower):
        score -= 10
        issues.append("Question opening is less natural.")
    if re.search(r"https?://|PREFIX|SELECT|WHERE|FILTER|rdf:|rdfs:|wd:", text, flags=re.I):
        score -= 35
        issues.append("Question exposes query syntax or raw identifiers.")
    if "label" in lower and re.search(r"\b(label|iri|uri|identifier)\b", lower):
        score -= 15
        issues.append("Question sounds schema- or label-oriented.")
    if sparql and text and text.lower() in sparql.lower():
        score -= 10
        issues.append("Question appears copied into the SPARQL text.")
    score = max(0, min(100, score))
    if score >= 85:
        label = "human-like"
    elif score >= 70:
        label = "mostly natural"
    elif score >= 50:
        label = "needs wording review"
    else:
        label = "not natural enough"
    return {"score": score, "label": label, "issues": issues}


def novelty_metrics(question: str, selected_examples: list[dict]) -> dict:
    tokens = question_tokens(question)
    best_similarity = 0.0
    closest_example = ""
    for example in selected_examples or []:
        similarity = jaccard(tokens, question_tokens(str(example.get("question") or "")))
        if similarity > best_similarity:
            best_similarity = similarity
            closest_example = str(example.get("id") or "")
    score = max(0, round((1.0 - best_similarity) * 100))
    return {
        "score": score,
        "closest_example_id": closest_example,
        "max_similarity_to_selected_example": round(best_similarity, 3),
    }


def grounding_metrics(sparql: str, run: dict) -> dict:
    referenced = sparql_iris(sparql)
    kg = run.get("kg_delta") if isinstance(run.get("kg_delta"), dict) else {}
    context_iris = set()
    for key in ("context_iris", "node_iris", "fetched_node_iris", "added_node_iris"):
        context_iris.update(str(value) for value in kg.get(key) or [] if str(value))
    for seed in run.get("selected_seed_entities") or []:
        if isinstance(seed, dict) and seed.get("iri"):
            context_iris.add(str(seed["iri"]))
    covered = referenced & context_iris
    coverage = None if not referenced else round(len(covered) / len(referenced), 3)
    return {
        "referenced_iri_count": len(referenced),
        "covered_iri_count": len(covered),
        "coverage": coverage,
        "available": bool(context_iris),
        "method": "local heuristic over generated SPARQL IRIs and fetched KG terms",
    }


def run_evaluation(run: dict) -> dict:
    validation = run.get("validation") if isinstance(run.get("validation"), dict) else {}
    kg = run.get("kg_delta") if isinstance(run.get("kg_delta"), dict) else {}
    row_count = validation.get("row_count")
    if row_count is None:
        row_count = len(validation.get("bindings") or [])
    naturalness = naturalness_metrics(str(run.get("question") or ""), str(run.get("sparql") or ""))
    novelty = novelty_metrics(str(run.get("question") or ""), run.get("selected_examples") or [])
    sparql_shape = sparql_shape_metrics(str(run.get("sparql") or ""), run.get("features") or [])
    grounding = grounding_metrics(str(run.get("sparql") or ""), run)
    accepted = bool(run.get("accepted") or validation.get("accepted"))
    summary_parts = [
        "validated" if accepted else "not validated",
        f"{naturalness['label']} wording",
        f"{as_int(row_count)} rows",
    ]
    return {
        "type": "local heuristic signals",
        "validation_passed": accepted,
        "row_count": as_int(row_count),
        "new_triples": as_int(kg.get("new_triples")),
        "endpoint_triples_fetched": as_int(kg.get("fresh_triples")),
        "naturalness": naturalness,
        "novelty": novelty,
        "grounding": grounding,
        "sparql_shape": sparql_shape,
        "summary": "; ".join(summary_parts),
    }


def as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def question_cards(root: Path, dataset: str, endpoint: str = "", max_questions: int = 25) -> list[dict]:
    cards: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for path in generated_files(root, dataset):
        try:
            data = load_yaml_mapping(path)
        except Exception:
            continue
        dataset_meta = data.get("dataset") if isinstance(data.get("dataset"), dict) else {}
        file_endpoint = str(dataset_meta.get("endpoint") or "").strip()
        for entry in data.get("questions") or []:
            if not isinstance(entry, dict):
                continue
            entry_endpoint = str(entry.get("endpoint") or file_endpoint or endpoint).strip()
            if endpoint and entry_endpoint and not same_endpoint(entry_endpoint, endpoint):
                continue
            question = extract_question_text(entry)
            sparql = extract_sparql(entry)
            key = (question, sparql)
            if not question or not sparql or key in seen:
                continue
            seen.add(key)
            stored_validation = entry.get("validation") if isinstance(entry.get("validation"), dict) else {}
            if not stored_validation:
                stored_validation = {
                    "status": "accepted",
                    "accepted": True,
                    "message": "Accepted during generation; validation bindings were not stored in the generated YAML.",
                    "bindings": [],
                }
            cards.append({
                "id": entry.get("id"),
                "question": question,
                "sparql": sparql,
                "features": entry.get("features") or [],
                "classes": entry.get("classes") or [],
                "properties": entry.get("properties") or [],
                "endpoint": entry_endpoint,
                "source_file": relative_to_root(path, root),
                "source": entry.get("source") if isinstance(entry.get("source"), dict) else {},
                "model": dataset_meta.get("model") or "",
                "federated": bool(entry.get("federated")),
                "llm_judge": entry.get("llm_judge") if isinstance(entry.get("llm_judge"), dict) else {},
                "validation": stored_validation,
            })
            if len(cards) >= max_questions:
                return cards
    return cards


def validation_backfill_path(root: Path, dataset: str) -> Path:
    return dataset_dir(root, dataset) / "generated" / VALIDATION_BACKFILL_FILE


def validation_backfill_key(source_file: str, question_id: Any) -> str:
    return f"{source_file}::{question_id}"


def load_validation_backfill(root: Path = ROOT, dataset: str = "") -> dict[str, dict]:
    path = validation_backfill_path(root, dataset)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    rows = data.get("validations") if isinstance(data, dict) else []
    if not isinstance(rows, list):
        return {}
    out: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        source_file = str(row.get("source_file") or "")
        raw_question_id = row.get("question_id")
        question_id = "" if raw_question_id is None else str(raw_question_id)
        if not source_file or not question_id:
            continue
        out[validation_backfill_key(source_file, question_id)] = row
    return out


def example_questions(root: Path, dataset: str, endpoint: str = "", max_examples: int = 120) -> list[dict]:
    cfg = load_dataset_config(root, dataset)
    seed_path = dataset_dir(root, dataset) / (cfg.get("seed_questions") or "seed_questions.yml")
    entries = read_seed_questions(seed_path)
    examples: list[dict] = []
    for entry in entries:
        entry_endpoints = question_endpoint_values(entry)
        if endpoint and entry_endpoints and not any(same_endpoint(value, endpoint) for value in entry_endpoints):
            continue
        question = extract_question_text(entry)
        sparql = extract_sparql(entry)
        if not question or not sparql:
            continue
        examples.append({
            "id": str(entry.get("id") or f"example-{len(examples) + 1}"),
            "question": question,
            "sparql": sparql,
            "features": entry.get("features") or [],
            "classes": entry.get("classes") or [],
            "properties": entry.get("properties") or [],
            "endpoint": entry_endpoints[0] if entry_endpoints else endpoint,
        })
        if len(examples) >= max_examples:
            break
    return examples


def example_lookup(examples: list[dict]) -> dict[str, dict]:
    return {str(example.get("id")): example for example in examples if example.get("id") is not None}


def example_entry_for_prompt(example: dict) -> dict:
    return {
        "id": example.get("id"),
        "question": {"en": example.get("question") or ""},
        "features": example.get("features") or [],
        "classes": example.get("classes") or [],
        "properties": example.get("properties") or [],
        "query": {"sparql": example.get("sparql") or ""},
        "endpoint": example.get("endpoint") or "",
    }


def select_examples_by_id(examples: list[dict], example_ids: list[str]) -> list[dict]:
    by_id = example_lookup(examples)
    selected: list[dict] = []
    missing: list[str] = []
    for raw_id in example_ids:
        example_id = str(raw_id)
        example = by_id.get(example_id)
        if example is None:
            missing.append(example_id)
        else:
            selected.append(example)
    if missing:
        raise DemoError(f"Example question id(s) not found: {', '.join(missing[:5])}")
    if not selected:
        raise DemoError("Select at least one example question")
    return selected


def seed_entity_records(seed_entities: list[str], graph_payload: dict | None = None) -> list[dict]:
    labels: dict[str, str] = {}
    classes_by_iri: dict[str, list[dict]] = {}
    if graph_payload:
        for seed in graph_payload.get("seed_entities") or []:
            iri = str(seed.get("iri") or "")
            if iri:
                labels[iri] = str(seed.get("label") or iri)
                classes_by_iri[iri] = seed.get("classes") or []
        for node in graph_payload.get("nodes") or []:
            iri = str(node.get("iri") or "")
            if iri and iri not in labels:
                labels[iri] = str(node.get("label") or iri)
                classes_by_iri[iri] = node.get("classes") or []
    return [
        {
            "iri": str(iri),
            "label": labels.get(str(iri), str(iri)),
            "classes": classes_by_iri.get(str(iri), []),
        }
        for iri in seed_entities
        if str(iri)
    ]


TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}")
ATTEMPT_RE = re.compile(r"^## Attempt\s+(\d+)\s+\(target question id\s+([^)]+)\)", re.MULTILINE)
CONTEXT_ANCHOR_HEADER_RE = re.compile(r"^- Context anchor:\s+(.+)$", re.MULTILINE)


def generated_log_path_for_source(root: Path, source_file: str) -> Path | None:
    if not source_file:
        return None
    source = root / source_file
    match = TIMESTAMP_RE.search(source.name)
    if not match:
        return None
    path = source.parent / f"generate_endpoint_questions_log_{match.group(0)}.md"
    return path if path.exists() else None


def unindent_log_block(text: str) -> str:
    lines = text.splitlines()
    out: list[str] = []
    for line in lines:
        out.append(line[4:] if line.startswith("    ") else line)
    return "\n".join(out).strip()


def section_between(text: str, start_heading: str, end_headings: list[str]) -> str:
    start = text.find(start_heading)
    if start < 0:
        return ""
    start += len(start_heading)
    end = len(text)
    for heading in end_headings:
        idx = text.find(heading, start)
        if idx >= 0:
            end = min(end, idx)
    return text[start:end].strip("\n")


def parse_example_ids_from_log_block(block: str) -> list[str]:
    text = unindent_log_block(section_between(block, "### Few-shot examples", ["### Bootstrap subgraph", "### Prompt", "### Outcome"]))
    ids: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            value = stripped[2:].strip()
            if value and value not in ids:
                ids.append(value)
    return ids


def parse_context_anchor_from_log_block(block: str) -> dict:
    text = unindent_log_block(section_between(
        block,
        "### Context anchor",
        ["### Few-shot examples", "### Bootstrap subgraph", "### Prompt", "### Outcome"],
    ))
    if not text:
        return {}
    try:
        data = yaml.safe_load(text) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def parse_context_anchor_from_log_header(header: str) -> dict:
    match = CONTEXT_ANCHOR_HEADER_RE.search(header)
    if not match:
        return {}
    value = match.group(1).strip()
    if not value or value.lower() in {"disabled", "none", "sampled per attempt"}:
        return {}
    return {"id": value}


def parse_bootstrap_record_from_log_block(block: str) -> dict:
    text = unindent_log_block(section_between(block, "### Bootstrap subgraph", ["### Prompt", "### LLM response", "### Outcome"]))
    if not text:
        return {}
    try:
        data = yaml.safe_load(text) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def parse_prompt_meta_from_log_block(block: str, bootstrap_record: dict) -> dict:
    prompt_text = unindent_log_block(section_between(block, "### Prompt", ["### LLM response", "### Outcome"]))
    prompt_triples = bootstrap_record.get("prompt_triples")
    prompt_characters = bootstrap_record.get("prompt_characters")
    if prompt_characters is None and prompt_text:
        prompt_characters = len(prompt_text)
    return {
        "subgraph_triples": prompt_triples,
        "characters": prompt_characters,
        "text": prompt_text,
    }


def parse_generation_log(path: Path, root: Path = ROOT) -> dict[str, dict]:
    """Parse accepted attempts from a generated endpoint Markdown log.

    The logs predate the UI run schema, so this parser extracts stable
    structured sections and preserves the prompt text when it is present.
    """
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = list(ATTEMPT_RE.finditer(text))
    header_context_anchor = parse_context_anchor_from_log_header(text[: matches[0].start()] if matches else text)
    attempts: dict[str, dict] = {}
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end]
        if "### Outcome: Accepted" not in block:
            continue
        question_id = match.group(2).strip()
        bootstrap_record = parse_bootstrap_record_from_log_block(block)
        prompt_meta = parse_prompt_meta_from_log_block(block, bootstrap_record)
        attempts[question_id] = {
            "attempt": int(match.group(1)),
            "question_id": question_id,
            "example_ids": parse_example_ids_from_log_block(block),
            "context_anchor": parse_context_anchor_from_log_block(block) or header_context_anchor,
            "bootstrap": bootstrap_record,
            "prompt": prompt_meta,
            "log_file": relative_to_root(path, root),
        }
    return attempts


def run_from_question_card(card: dict, index: int, examples_by_id: dict[str, dict],
                           graph_payload: dict | None = None,
                           local_graph: Graph | None = None,
                           log_attempt: dict | None = None,
                           validation_backfill: dict | None = None) -> dict:
    source = card.get("source") if isinstance(card.get("source"), dict) else {}
    log_attempt = log_attempt or {}
    bootstrap = log_attempt.get("bootstrap") if isinstance(log_attempt.get("bootstrap"), dict) else {}
    example_ids = [str(v) for v in source.get("few_shot_example_ids") or [] if str(v)]
    if not example_ids:
        example_ids = [str(v) for v in log_attempt.get("example_ids") or [] if str(v)]
    context_anchor = log_attempt.get("context_anchor") if isinstance(log_attempt.get("context_anchor"), dict) else {}
    context_anchor_id = str(context_anchor.get("id") or "").strip()
    if not example_ids and context_anchor_id:
        example_ids = [context_anchor_id]
    seed_entities = [str(v) for v in source.get("bootstrap_seed_entities") or [] if str(v)]
    if not seed_entities:
        seed_entities = [str(v) for v in bootstrap.get("seed_entities") or [] if str(v)]
    context_anchor_record: dict[str, Any] = {}
    if context_anchor_id:
        anchor_example = examples_by_id.get(context_anchor_id, {})
        context_anchor_record = {
            "id": context_anchor_id,
            "question": anchor_example.get("question") or "",
            "sparql": anchor_example.get("sparql") or "",
            "endpoint": context_anchor.get("endpoint") or anchor_example.get("endpoint") or "",
            "bindings_note": context_anchor.get("bindings_note") or "",
        }
    selected_examples = [
        {
            "id": example_id,
            "question": examples_by_id.get(example_id, {}).get("question", example_id),
            "role": "legacy context anchor" if context_anchor_id and example_id == context_anchor_id else "few-shot example",
        }
        for example_id in example_ids
    ]
    validation = validation_backfill or card.get("validation") or {}
    bindings = validation.get("bindings") or []
    row_count = validation.get("row_count")
    if row_count is None and isinstance(bindings, list) and bindings:
        row_count = len(bindings)
    accepted = validation.get("accepted")
    if accepted is None:
        accepted = True
    status = validation.get("status") or ("accepted" if accepted else "rejected")
    triples_before = bootstrap.get("triples_before")
    triples_after = bootstrap.get("triples_after")
    fresh_triples = bootstrap.get("fresh_triples")
    new_triples = bootstrap.get("new_cache_triples")
    prompt_meta = log_attempt.get("prompt") if isinstance(log_attempt.get("prompt"), dict) else {}
    run = {
        "id": f"replay-{card.get('id') or index}",
        "status": status,
        "accepted": bool(accepted),
        "created_at": "",
        "question": card.get("question") or "",
        "sparql": card.get("sparql") or "",
        "endpoint": card.get("endpoint") or "",
        "model": card.get("model") or "",
        "features": card.get("features") or [],
        "selected_seed_entities": seed_entity_records(seed_entities, graph_payload),
        "selected_examples": selected_examples,
        "context_anchor": context_anchor_record,
        "validation": {
            "accepted": bool(accepted),
            "message": validation.get("message") or "Accepted during replay import",
            "bindings": bindings,
            "row_count": row_count,
            "witness_query": validation.get("witness_query") or "",
            "witness_bindings": validation.get("witness_bindings") or [],
            "witness_error": validation.get("witness_error") or "",
        },
        "kg_delta": {
            "persisted": True,
            "triples_before": triples_before,
            "fresh_triples": fresh_triples,
            "new_triples": new_triples,
            "triples_after": triples_after,
            "node_iris": seed_entities,
            "fetched_node_iris": seed_entities,
            "added_node_iris": [],
            "expansion": bootstrap.get("expanded") or [],
        },
        "prompt": {
            "example_count": len(selected_examples),
            "subgraph_triples": prompt_meta.get("subgraph_triples"),
            "characters": prompt_meta.get("characters"),
            "text": prompt_meta.get("text") or "",
        },
        "generation": {
            "raw_response": "",
            "parsed": bool(card.get("sparql")),
        },
        "llm_judge": card.get("llm_judge") if isinstance(card.get("llm_judge"), dict) else {},
        "log_file": log_attempt.get("log_file") or "",
        "log_attempt": log_attempt.get("attempt"),
        "source_file": card.get("source_file") or "",
        "output": card.get("source_file") or "",
    }
    run["evaluation"] = run_evaluation(run)
    run["query_graph"] = sparql_matched_subgraph(
        local_graph or Graph(), run["sparql"], run["validation"]["bindings"],
        run["validation"]["witness_bindings"],
    )
    return run


def runs_from_question_cards(cards: list[dict], examples: list[dict], graph_payload: dict | None = None,
                             local_graph: Graph | None = None,
                             root: Path = ROOT, validation_backfill: dict[str, dict] | None = None) -> list[dict]:
    by_id = example_lookup(examples)
    log_cache: dict[str, dict[str, dict]] = {}
    validation_backfill = validation_backfill or {}
    runs: list[dict] = []
    for index, card in enumerate(cards, start=1):
        source_file = str(card.get("source_file") or "")
        attempts = log_cache.get(source_file)
        if attempts is None:
            log_path = generated_log_path_for_source(root, source_file)
            attempts = parse_generation_log(log_path, root=root) if log_path else {}
            log_cache[source_file] = attempts
        log_attempt = attempts.get(str(card.get("id") or ""))
        validation_record = validation_backfill.get(validation_backfill_key(source_file, card.get("id")))
        runs.append(run_from_question_card(
            card, index, by_id, graph_payload, local_graph, log_attempt, validation_record,
        ))
    return runs


def enrich_session_payload(payload: dict, root: Path = ROOT, dataset: str = "",
                           scope: str = DEFAULT_SCOPE) -> dict:
    cfg = load_dataset_config(root, dataset)
    paths = scope_paths(root, dataset, scope)
    bootstrap = paths["bootstrap"]
    local_graph = Graph()
    if has_bootstrap_content(bootstrap):
        local_graph = load_graph(bootstrap)
        current_graph = payload.get("graph") if isinstance(payload.get("graph"), dict) else {}
        current_stats = current_graph.get("stats") if isinstance(current_graph.get("stats"), dict) else {}
        max_edges = as_int(current_stats.get("shown_edges")) or 160
        payload["graph"] = graph_to_payload(local_graph, max_edges=max_edges)
    endpoint = str(payload.get("dataset", {}).get("endpoint") or configured_endpoint(cfg) or "").strip()
    if not endpoint:
        endpoint = endpoint_from_manifest(paths["manifest"])
    examples = example_questions(root, dataset, endpoint=endpoint)
    questions = question_cards(root, dataset, endpoint=endpoint)
    if questions:
        payload["questions"] = questions
    else:
        questions = payload.get("questions") if isinstance(payload.get("questions"), list) else []
    payload["example_questions"] = examples
    validation_backfill = load_validation_backfill(root, dataset)
    payload["runs"] = runs_from_question_cards(
        questions, examples, payload.get("graph") or {}, local_graph=local_graph,
        root=root, validation_backfill=validation_backfill,
    )
    return payload


def replay_path(root: Path, dataset: str, scope: str) -> Path:
    return scope_paths(root, dataset, scope)["replay"]


def build_replay_payload(root: Path = ROOT, dataset: str = "", scope: str = DEFAULT_SCOPE,
                         max_edges: int = 120, max_questions: int = 25) -> dict:
    cfg = validate_dataset_scope(root, dataset, scope)
    paths = scope_paths(root, dataset, scope)
    bootstrap = paths["bootstrap"]
    if not has_bootstrap_content(bootstrap):
        raise DemoError(f"Bootstrap KG not found: {relative_to_root(bootstrap, root)}")
    endpoint = configured_endpoint(cfg)
    if not endpoint:
        endpoint = endpoint_from_manifest(paths["manifest"])

    graph = load_graph(bootstrap)
    graph_payload = graph_to_payload(graph, max_edges=max_edges)
    examples = example_questions(root, dataset, endpoint=endpoint)
    questions = question_cards(root, dataset, endpoint=endpoint, max_questions=max_questions)
    validation_backfill = load_validation_backfill(root, dataset)
    mtime = datetime.fromtimestamp(bootstrap.stat().st_mtime).isoformat(timespec="seconds")
    return {
        "dataset": {
            "name": dataset,
            "description": cfg.get("description") or dataset,
            "domain": cfg.get("domain") or "",
            "endpoint": endpoint,
            "scope": scope,
            "scope_label": scope_label(scope),
        },
        "mode": "replay",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "artifacts": {
            "bootstrap_kg": relative_to_root(bootstrap, root),
            "bootstrap_mtime": mtime,
            "manifest": relative_to_root(paths["manifest"], root) if paths["manifest"].exists() else "",
            "generated_files": [relative_to_root(p, root) for p in generated_files(root, dataset)],
        },
        "graph": graph_payload,
        "example_questions": examples,
        "questions": questions,
        "runs": runs_from_question_cards(
            questions, examples, graph_payload, local_graph=graph,
            root=root, validation_backfill=validation_backfill,
        ),
        "pipeline": [
            {"id": "seed", "label": "Seed entities", "status": "complete"},
            {"id": "expand", "label": "KG expansion", "status": "replay"},
            {"id": "prompt", "label": "Prompt context", "status": "replay"},
            {"id": "generate", "label": "Generated question + SPARQL", "status": "replay"},
            {"id": "validate", "label": "Validation", "status": "accepted"},
        ],
        "commands": {
            "prepare_replay": f"python3 -m demo.prepare_replay --dataset {dataset}"
            + ("" if scope == DEFAULT_SCOPE else f" --scope {scope}"),
            "run_server": "python3 -m demo.server --host 127.0.0.1 --port 8765",
        },
    }


def write_replay_payload(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_replay_payload(root: Path = ROOT, dataset: str = "", scope: str = DEFAULT_SCOPE) -> dict:
    path = replay_path(root, dataset, scope)
    if not path.exists():
        raise DemoError(
            f"Replay artifact not found: {relative_to_root(path, root)}. "
            f"Run python3 -m demo.prepare_replay --dataset {dataset}"
            + ("" if scope == DEFAULT_SCOPE else f" --scope {scope}")
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return enrich_session_payload(payload, root=root, dataset=dataset, scope=scope)


def load_session_payload(root: Path = ROOT, dataset: str = "", scope: str = DEFAULT_SCOPE) -> dict:
    validate_dataset_scope(root, dataset, scope)
    path = replay_path(root, dataset, scope)
    if path.exists():
        return load_replay_payload(root=root, dataset=dataset, scope=scope)
    payload = build_replay_payload(root=root, dataset=dataset, scope=scope)
    payload["mode"] = "local_kg"
    payload.setdefault("artifacts", {})["replay"] = relative_to_root(path, root)
    payload["artifacts"]["replay_missing"] = True
    return payload


def merge_graph(target: Graph, source: Graph) -> int:
    before = len(target)
    for triple in source:
        target.add(triple)
    return len(target) - before


def expand_seed_entities(root: Path = ROOT, dataset: str = "", scope: str = DEFAULT_SCOPE,
                         endpoint: str = "", seed_entities: list[str] | None = None,
                         persist: bool = False, timeout: int = 30,
                         per_seed_entity_limit: int = 40) -> dict:
    cfg = validate_dataset_scope(root, dataset, scope)
    paths = scope_paths(root, dataset, scope)
    endpoint = endpoint or configured_endpoint(cfg) or endpoint_from_manifest(paths["manifest"])
    if not endpoint:
        raise DemoError("No endpoint URL available for this dataset/scope")
    if not seed_entities:
        raise DemoError("Select at least one seed entity")

    fresh = Graph()
    endpoint_used = endpoint
    for iri in seed_entities[:5]:
        construct = build_construct_query(iri, per_seed_entity_limit, include_labels=True)
        subgraph, endpoint_used = query_endpoint_graph(endpoint, construct, timeout)
        merge_graph(fresh, subgraph)

    added = 0
    triples_after = None
    if persist:
        cache = load_graph(paths["bootstrap"])
        added = merge_graph(cache, fresh)
        paths["bootstrap"].parent.mkdir(parents=True, exist_ok=True)
        cache.serialize(destination=str(paths["bootstrap"]), format=format_for_path(paths["bootstrap"]))
        triples_after = len(cache)

    return {
        "endpoint": endpoint_used,
        "seed_entities": seed_entities[:5],
        "persisted": persist,
        "new_triples": added,
        "triples_after": triples_after,
        "graph": graph_to_payload(fresh, max_edges=120),
        "turtle": subgraph_to_turtle(fresh) if fresh else "",
    }


def normalize_binding_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            "type": value.get("type"),
            "value": value.get("value"),
            "datatype": value.get("datatype"),
            "xml:lang": value.get("xml:lang"),
        }
    return str(value)


def normalize_bindings(payload: Any, max_rows: int = 20) -> list[dict]:
    if isinstance(payload, dict) and "ask" in payload:
        return [{"ask": bool(payload["ask"])}]
    if not isinstance(payload, list):
        return []
    rows: list[dict] = []
    for row in payload[:max_rows]:
        if not isinstance(row, dict):
            continue
        rows.append({key: normalize_binding_value(value) for key, value in row.items()})
    return rows


def validate_sparql(endpoint: str, sparql: str, timeout: int = 30, row_limit: int = 10) -> dict:
    if not endpoint:
        raise DemoError("Endpoint URL is required")
    if not sparql.strip():
        raise DemoError("SPARQL query is required")
    ok, payload, endpoint_used = execute_endpoint_sparql(endpoint, sparql, timeout, row_limit)
    bindings = normalize_bindings(payload)
    accepted = bool(ok and ((bindings and "ask" not in bindings[0]) or (bindings and bindings[0].get("ask") is True)))
    if ok and isinstance(payload, list):
        accepted = len(payload) > 0
    return {
        "ok": bool(ok),
        "accepted": accepted,
        "endpoint": endpoint_used,
        "bindings": bindings,
        "row_count": len(payload) if isinstance(payload, list) else len(bindings),
        "message": "Validation passed" if accepted else ("Generated SPARQL returned 0 result rows" if ok else str(payload)),
    }


def check_endpoint_health(endpoint: str, timeout: int = 3) -> dict:
    """Fast availability probe for the interactive demo path.

    Use the same endpoint URL/method fallback as validation so the UI does not
    reject endpoints that work only with GET or a trailing-slash variant.
    """
    query = "ASK { ?s ?p ?o }"
    try:
        payload, endpoint_used = query_endpoint_json(endpoint, query, timeout)
    except Exception as exc:
        message = str(exc)
        return {
            "ok": False,
            "endpoint": endpoint,
            "message": message,
            "errors": [message],
        }
    else:
        return {
            "ok": True,
            "endpoint": endpoint_used,
            "message": "Endpoint answered a small ASK query",
            "ask": bool(payload.get("boolean") if isinstance(payload, dict) else payload),
        }


def validation_failure_category(validation: dict) -> str:
    if validation.get("accepted"):
        return ""
    if validation.get("ok") is False:
        return "SPARQL execution error"
    if validation.get("row_count") == 0:
        return "Zero-row validation"
    return "Validation failed"


def build_repair_prompt(original_prompt: str, question: str, sparql: str, validation: dict,
                        endpoint: str) -> str:
    validation_message = validation.get("message") or "Validation failed"
    row_count = validation.get("row_count")
    return f"""{original_prompt}

The generated SPARQL did not validate against the endpoint, so repair it once.

Endpoint:
{endpoint}

Failed question:
{question}

Failed SPARQL:
```sparql
{sparql}
```

Validation result:
- message: {validation_message}
- rows returned: {row_count}

Return exactly one YAML question entry. Keep the question answerable from the
endpoint, prefer IRIs and triple patterns present in the context above, and make
the SPARQL return at least one row when executed against the endpoint.
"""


def bounded_text(value: Any, limit: int = 4000) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def safe_error_text(value: Any, secret: str = "", limit: int = 1000) -> str:
    text = bounded_text(value, limit)
    if secret:
        text = text.replace(secret, "[redacted]")
    return text


def parse_json_object(text: str) -> dict:
    raw = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.I | re.S)
    if fence:
        raw = fence.group(1).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            value = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def clamp_score(value: Any, minimum: int = 1, maximum: int = 5) -> int | None:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(minimum, min(maximum, score))


def normalize_judge_response(raw_response: str, model: str) -> dict:
    data = parse_json_object(raw_response)
    if not data:
        return {
            "status": "error",
            "model": model,
            "message": "Judge response was not valid JSON",
            "raw_response": bounded_text(raw_response, 2000),
        }
    raw_scores = data.get("scores") if isinstance(data.get("scores"), dict) else {}
    scores = {
        key: clamp_score(raw_scores.get(key) if raw_scores else data.get(key))
        for key in ("naturalness", "answerability", "sparql_alignment", "scientific_usefulness")
    }
    scores = {key: value for key, value in scores.items() if value is not None}
    overall = clamp_score(data.get("overall") or data.get("overall_score"))
    if overall is None and scores:
        overall = round(sum(scores.values()) / len(scores))
    decision = str(data.get("decision") or "").strip().lower()
    if decision not in {"pass", "review", "fail"}:
        if overall is None:
            decision = "review"
        elif overall >= 4:
            decision = "pass"
        elif overall <= 2:
            decision = "fail"
        else:
            decision = "review"
    concerns = data.get("concerns") if isinstance(data.get("concerns"), list) else []
    return {
        "status": "completed",
        "model": model,
        "overall_score": overall,
        "decision": decision,
        "scores": scores,
        "rationale": bounded_text(data.get("rationale") or data.get("reason") or "", 1000),
        "concerns": [bounded_text(item, 240) for item in concerns if str(item).strip()][:5],
        "raw_response": bounded_text(raw_response, 2000),
    }


def build_judge_prompt(run: dict) -> str:
    validation = run.get("validation") if isinstance(run.get("validation"), dict) else {}
    kg = run.get("kg_delta") if isinstance(run.get("kg_delta"), dict) else {}
    examples = [
        {"id": item.get("id"), "question": item.get("question")}
        for item in (run.get("selected_examples") or [])[:5]
        if isinstance(item, dict)
    ]
    seeds = [
        {"label": item.get("label"), "iri": item.get("iri")}
        for item in (run.get("selected_seed_entities") or [])[:5]
        if isinstance(item, dict)
    ]
    bindings = validation.get("bindings") if isinstance(validation.get("bindings"), list) else []
    payload = {
        "endpoint": run.get("endpoint") or "",
        "question": run.get("question") or "",
        "sparql": run.get("sparql") or "",
        "validation": {
            "accepted": bool(validation.get("accepted")),
            "row_count": validation.get("row_count"),
            "message": validation.get("message") or "",
            "sample_bindings": bindings[:3],
        },
        "local_kg_update": {
            "endpoint_triples_fetched": kg.get("fresh_triples"),
            "new_triples_in_local_kg": kg.get("new_triples"),
            "persisted": kg.get("persisted"),
        },
        "selected_seed_entities": seeds,
        "selected_example_questions": examples,
    }
    return f"""Evaluate this generated question-SPARQL pair.

Return exactly one JSON object with this shape:
{{
  "decision": "pass" | "review" | "fail",
  "overall": 1-5,
  "scores": {{
    "naturalness": 1-5,
    "answerability": 1-5,
    "sparql_alignment": 1-5,
    "scientific_usefulness": 1-5
  }},
  "rationale": "one or two sentences",
  "concerns": ["short issue", "..."]
}}

Scoring guidance:
- naturalness: the question sounds like a natural user/scientist question.
- answerability: endpoint validation and result rows support that it can be answered.
- sparql_alignment: the SPARQL actually answers the question.
- scientific_usefulness: the question is meaningful for the dataset domain.

Generated pair and evidence:
{json.dumps(payload, indent=2, ensure_ascii=False)}
"""


def judge_generated_run(run: dict, model: str, api_key: str) -> dict:
    if not run.get("question") or not run.get("sparql"):
        return {
            "status": "skipped",
            "model": model,
            "message": "No parsed question and SPARQL were available for judging.",
        }
    prompt = build_judge_prompt(run)
    try:
        raw = call_openrouter(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model,
            api_key,
        )
    except Exception as exc:
        message = safe_error_text(exc, api_key)
        return {
            "status": "error",
            "model": model,
            "message": message,
        }
    result = normalize_judge_response(raw, model)
    result["prompt_characters"] = len(prompt)
    return result


def generation_attempt(attempt: int, role: str, raw_response: str = "",
                       parsed: bool = False, question: str = "",
                       sparql: str = "", validation: dict | None = None,
                       error: str = "") -> dict:
    record = {
        "attempt": attempt,
        "role": role,
        "raw_response": raw_response,
        "parsed": parsed,
        "question": question,
        "sparql": sparql,
        "accepted": bool((validation or {}).get("accepted")),
        "validation": validation or {},
    }
    if error:
        record["error"] = error
    return record


def apply_question_metadata(question_entry: dict, run_base: dict, endpoint: str,
                            selected_examples: list[dict], seed_entities: list[str]) -> None:
    sparql = run_base["sparql"]
    federated_services = service_endpoints(sparql)
    federated = bool(federated_services)
    keyword = first_sparql_keyword(sparql) or "SELECT"
    question_entry["features"] = question_entry.get("features") or sparql_features(keyword, sparql, federated)
    if not question_entry.get("classes") or not question_entry.get("properties"):
        classes, properties = infer_used_terms(sparql)
        if not question_entry.get("classes"):
            question_entry["classes"] = classes
        if not question_entry.get("properties"):
            question_entry["properties"] = properties
    question_entry["endpoint"] = endpoint
    question_entry["federated"] = federated
    if federated_services:
        question_entry["federates_with"] = federated_services
    question_entry["source"] = {
        "few_shot_example_ids": [example["id"] for example in selected_examples],
        "bootstrap_seed_entities": seed_entities[:5],
    }
    run_base["features"] = question_entry.get("features") or []


def first_sparql_keyword(sparql: str) -> str:
    for raw_line in sparql.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        word = line.split(None, 1)[0].upper()
        if word in {"PREFIX", "BASE"}:
            continue
        return word
    return ""


def graph_node_iris(graph_payload: dict) -> list[str]:
    iris = [
        str(node.get("iri"))
        for node in graph_payload.get("nodes") or []
        if str(node.get("iri") or "").startswith("http")
    ]
    return sorted(dict.fromkeys(iris))


def graph_term_iris(graph: Graph) -> list[str]:
    iris: set[str] = set()
    for subject, predicate, obj in graph:
        for term in (subject, predicate, obj):
            if isinstance(term, URIRef) and str(term).startswith("http"):
                iris.add(str(term))
    return sorted(iris)


ProgressCallback = Callable[[str, str, Any], None]


def report_progress(progress: ProgressCallback | None, phase: str, message: str,
                    details: dict[str, Any] | None = None) -> None:
    if progress is not None:
        progress(phase, message, details or {})


def expansion_candidate_score(iri: str, selected: set[str]) -> int:
    return 100 if iri in selected else 40


def expansion_seed_candidates(graph: Graph, selected_iris: list[str],
                              max_candidates: int = 12) -> list[str]:
    selected = [iri for iri in selected_iris if iri.startswith(("http://", "https://"))]
    selected_set = set(selected)
    candidates: dict[str, int] = {}
    for index, iri in enumerate(selected):
        candidates.setdefault(iri, index)
        node = URIRef(iri)
        adjacent: set[str] = set()
        for _, _, obj in graph.triples((node, None, None)):
            if isinstance(obj, URIRef):
                adjacent.add(str(obj))
        for subject, _, _ in graph.triples((None, None, node)):
            if isinstance(subject, URIRef):
                adjacent.add(str(subject))
        for neighbor in sorted(adjacent):
            if neighbor.startswith(("http://", "https://")):
                candidates.setdefault(neighbor, len(candidates))

    ranked = sorted(
        candidates,
        key=lambda iri: (-expansion_candidate_score(iri, selected_set), candidates[iri], iri),
    )
    return ranked[:max_candidates]


def generate_run(root: Path = ROOT, dataset: str = "", scope: str = DEFAULT_SCOPE,
                 endpoint: str = "", seed_entities: list[str] | None = None,
                 example_ids: list[str] | None = None, persist: bool = True,
                 model: str = DEFAULT_MODEL, timeout: int = 30,
                 per_seed_entity_limit: int = 40, validation_limit: int = 10,
                 max_expansion_candidates: int = 4, expansion_timeout: int | None = None,
                 endpoint_health_timeout: int = 3, judge_model: str = "",
                 progress: ProgressCallback | None = None) -> dict:
    report_progress(progress, "prepare", "Checking API key, selected seed entities, selected example questions, and local KG")
    api_key = openrouter_api_key(root)
    if not api_key:
        raise DemoError(f"{OPENROUTER_API_KEY_ENV} is not configured")
    seed_entities = [str(v) for v in (seed_entities or []) if str(v).strip()]
    if not seed_entities:
        raise DemoError("Select at least one seed entity")
    example_ids = [str(v) for v in (example_ids or []) if str(v).strip()]
    if not example_ids:
        raise DemoError("Select at least one example question")

    cfg = validate_dataset_scope(root, dataset, scope)
    paths = scope_paths(root, dataset, scope)
    endpoint = endpoint or configured_endpoint(cfg) or endpoint_from_manifest(paths["manifest"])
    if not endpoint:
        raise DemoError("No endpoint URL available for live generation")
    if not paths["bootstrap"].exists():
        raise DemoError(f"Knowledge graph not found: {relative_to_root(paths['bootstrap'], root)}")

    cache = load_graph(paths["bootstrap"])
    graph_before = len(cache)
    existing_triples = set(cache)
    base_payload = graph_to_payload(cache, max_edges=160)
    selected_seeds = seed_entity_records(seed_entities, base_payload)
    report_progress(progress, "prepare", f"Loaded local KG with {graph_before} triples", {
        "triples": graph_before,
        "selected_seed_count": len(seed_entities),
    })

    examples = example_questions(root, dataset, endpoint=endpoint)
    selected_examples = select_examples_by_id(examples, example_ids)
    prompt_examples = [example_entry_for_prompt(example) for example in selected_examples]
    examples_yaml = few_shot_examples_yaml(prompt_examples)
    report_progress(progress, "examples", f"Loaded {len(selected_examples)} selected example questions", {
        "example_ids": [example["id"] for example in selected_examples],
    })

    selected_example_summaries = [
        {"id": example["id"], "question": example["question"]}
        for example in selected_examples
    ]
    run_id = f"run-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    kg_delta = {
        "persisted": bool(persist),
        "triples_before": graph_before,
        "fresh_triples": 0,
        "new_triples": 0,
        "triples_after": graph_before,
        "node_iris": [],
        "fetched_node_iris": [],
        "added_node_iris": [],
        "expansion": [],
    }
    run_base = {
        "id": run_id,
        "status": "running",
        "accepted": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "question": "",
        "sparql": "",
        "endpoint": endpoint,
        "model": model,
        "features": [],
        "selected_seed_entities": selected_seeds,
        "selected_examples": selected_example_summaries,
        "validation": {
            "accepted": False,
            "message": "",
            "bindings": [],
            "row_count": 0,
            "witness_query": "",
            "witness_bindings": [],
            "witness_error": "",
        },
        "kg_delta": kg_delta,
        "prompt": {
            "example_count": len(selected_examples),
            "subgraph_triples": 0,
            "characters": 0,
            "text": "",
        },
        "generation": {
            "raw_response": "",
            "parsed": False,
            "attempts": [],
            "repair_attempted": False,
        },
        "llm_judge": {
            "status": "not_run",
            "model": judge_model or os.environ.get(JUDGE_MODEL_ENV) or model,
            "message": "LLM-as-Judge evaluation runs after a question and SPARQL are parsed.",
        },
        "diagnostics": {},
        "output": "",
        "error": "",
    }

    def result(expanded_graph: Graph) -> dict:
        run_base["evaluation"] = run_evaluation(run_base)
        run_base["query_graph"] = sparql_matched_subgraph(
            cache,
            str(run_base.get("sparql") or ""),
            run_base.get("validation", {}).get("bindings") or [],
            run_base.get("validation", {}).get("witness_bindings") or [],
        )
        return {
            "run": run_base,
            "graph": graph_to_payload(cache, max_edges=160),
            "expanded_graph": graph_to_payload(expanded_graph, max_edges=160),
        }

    report_progress(progress, "endpoint_check", "Checking whether the SPARQL endpoint is reachable", {
        "endpoint": endpoint,
        "timeout": endpoint_health_timeout,
    })
    endpoint_health = check_endpoint_health(endpoint, timeout=endpoint_health_timeout)
    run_base["diagnostics"]["endpoint_health"] = endpoint_health
    if not endpoint_health.get("ok"):
        message = endpoint_health.get("message") or "SPARQL endpoint did not answer the health check"
        run_base.update({
            "status": "rejected",
            "error": message,
        })
        run_base["validation"]["message"] = message
        run_base["diagnostics"].update({
            "failure_category": "Endpoint unavailable",
            "failure_reason": message,
        })
        report_progress(progress, "rejected", "SPARQL endpoint is not reachable; skipping OpenRouter generation", {
            "endpoint": endpoint,
            "error": message,
        })
        return result(Graph())
    endpoint_used = str(endpoint_health.get("endpoint") or endpoint)
    run_base["endpoint"] = endpoint_used

    fresh = Graph()
    expansion_records: list[dict] = []
    expansion_candidates = expansion_seed_candidates(cache, seed_entities, max_candidates=max_expansion_candidates)
    if not expansion_candidates:
        expansion_candidates = seed_entities[:5]
    report_progress(progress, "expand", f"Trying {len(expansion_candidates)} entities for endpoint triple fetching", {
        "selected_seed_count": len(seed_entities),
        "candidate_count": len(expansion_candidates),
    })
    for index, iri in enumerate(expansion_candidates, start=1):
        seed_record: dict[str, Any] = {
            "iri": iri,
            "source": "selected_seed_entity" if iri in set(seed_entities) else "one_hop_neighbor_of_selected_seed",
        }
        report_progress(progress, "expand", f"Fetching triples for entity {index}/{len(expansion_candidates)}", {
            "iri": iri,
            "source": seed_record["source"],
            "candidate_index": index,
            "candidate_total": len(expansion_candidates),
        })
        try:
            construct = build_construct_query(iri, per_seed_entity_limit, include_labels=True)
            seed_record["construct_query"] = construct
            subgraph, endpoint_used = query_endpoint_graph(endpoint_used, construct, expansion_timeout or timeout)
        except Exception as exc:
            seed_record["error"] = str(exc)
            expansion_records.append(seed_record)
            report_progress(progress, "expand_error", f"Endpoint triple fetch failed for entity {index}", {
                "iri": iri,
                "candidate_index": index,
                "candidate_total": len(expansion_candidates),
                "error": str(exc),
            })
            continue
        before_fresh = len(fresh)
        merge_graph(fresh, subgraph)
        seed_record.update({
            "endpoint": endpoint_used,
            "triples_returned": len(subgraph),
            "fresh_triples_added": len(fresh) - before_fresh,
        })
        expansion_records.append(seed_record)
        report_progress(progress, "expand", f"Entity {index} returned {len(subgraph)} endpoint triples", {
            "iri": iri,
            "candidate_index": index,
            "candidate_total": len(expansion_candidates),
            "triples_returned": len(subgraph),
            "fresh_triples_added": len(fresh) - before_fresh,
        })

    fresh_payload = graph_to_payload(fresh, max_edges=160)
    added_graph = Graph()
    for prefix, namespace in fresh.namespaces():
        added_graph.bind(prefix, namespace)
    for triple in fresh:
        if triple not in existing_triples:
            added_graph.add(triple)
    added_payload = graph_to_payload(added_graph, max_edges=160)
    new_triples = len(added_graph)
    graph_after = graph_before
    if persist and fresh:
        report_progress(progress, "merge", f"Updating local KG cache with {len(fresh)} fetched endpoint triples", {
            "fresh_triples": len(fresh),
            "new_triples": new_triples,
        })
        merge_graph(cache, fresh)
        paths["bootstrap"].parent.mkdir(parents=True, exist_ok=True)
        cache.serialize(destination=str(paths["bootstrap"]), format=format_for_path(paths["bootstrap"]))
        graph_after = len(cache)
    elif fresh:
        graph_after = graph_before + new_triples

    kg_delta = {
        "persisted": bool(persist),
        "triples_before": graph_before,
        "fresh_triples": len(fresh),
        "new_triples": new_triples,
        "triples_after": graph_after,
        "node_iris": graph_node_iris(fresh_payload),
        "fetched_node_iris": graph_node_iris(fresh_payload),
        "added_node_iris": graph_node_iris(added_payload),
        "context_iris": graph_term_iris(fresh),
        "expansion": expansion_records,
    }
    run_base["endpoint"] = endpoint_used
    run_base["kg_delta"] = kg_delta
    run_base["prompt"]["subgraph_triples"] = len(fresh)

    if not fresh:
        report_progress(progress, "rejected", "Endpoint triple fetch returned no triples; skipping OpenRouter generation", {
            "expansion_errors": len([record for record in expansion_records if record.get("error")]),
        })
        run_base.update({
            "status": "rejected",
            "error": "Endpoint triple fetch returned no triples",
        })
        run_base["validation"]["message"] = run_base["error"]
        run_base["diagnostics"] = {
            "failure_category": "Endpoint triple fetch error",
            "failure_reason": run_base["error"],
        }
        return result(fresh)

    report_progress(progress, "prompt", f"Building LLM prompt from {len(fresh)} fetched endpoint triples", {
        "subgraph_triples": len(fresh),
        "example_count": len(selected_examples),
    })
    prompt = build_endpoint_prompt(cfg, endpoint_used, examples_yaml, subgraph_to_turtle(fresh))
    run_base["prompt"]["characters"] = len(prompt)
    run_base["prompt"]["text"] = prompt
    report_progress(progress, "openrouter", f"Calling OpenRouter model {model}", {
        "model": model,
        "prompt_characters": len(prompt),
    })

    try:
        response = call_openrouter(
            [
                {"role": "system", "content": ENDPOINT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model,
            api_key,
        )
    except Exception as exc:
        message = safe_error_text(exc, api_key)
        run_base.update({"status": "rejected", "error": message})
        run_base["validation"]["message"] = message
        run_base["diagnostics"] = {
            "failure_category": "OpenRouter error",
            "failure_reason": message,
        }
        report_progress(progress, "rejected", "OpenRouter generation failed", {"error": message})
        return result(fresh)

    run_base["generation"]["raw_response"] = response
    report_progress(progress, "parse", "Parsing generated YAML from OpenRouter")
    parsed = parse_single_question(response)
    if not parsed:
        run_base.update({"status": "rejected", "error": "OpenRouter response could not be parsed as one YAML question"})
        run_base["validation"]["message"] = run_base["error"]
        run_base["generation"]["attempts"].append(generation_attempt(
            1, "initial", raw_response=response, error=run_base["error"],
        ))
        run_base["diagnostics"] = {
            "failure_category": "OpenRouter parse error",
            "failure_reason": run_base["error"],
        }
        report_progress(progress, "rejected", run_base["error"])
        return result(fresh)
    run_base["generation"]["parsed"] = True

    question_entry = normalize_question_entry(parsed, 1)
    question_text = extract_question_text(question_entry)
    sparql = extract_sparql(question_entry)
    run_base["question"] = question_text
    run_base["sparql"] = sparql
    if not sparql:
        run_base.update({"status": "rejected", "error": "Generated question did not include SPARQL"})
        run_base["validation"]["message"] = run_base["error"]
        run_base["generation"]["attempts"].append(generation_attempt(
            1, "initial", raw_response=response, parsed=True, question=question_text, error=run_base["error"],
        ))
        run_base["diagnostics"] = {
            "failure_category": "Missing SPARQL",
            "failure_reason": run_base["error"],
        }
        report_progress(progress, "rejected", run_base["error"])
        return result(fresh)

    report_progress(progress, "validate", "Executing generated SPARQL against the endpoint", {
        "question": question_text,
    })
    validation = validate_sparql(endpoint_used, sparql, timeout=timeout, row_limit=validation_limit)
    run_base["validation"] = validation
    run_base["endpoint"] = validation.get("endpoint") or endpoint_used
    run_base["accepted"] = bool(validation.get("accepted"))
    run_base["status"] = "accepted" if run_base["accepted"] else "rejected"
    run_base["generation"]["attempts"].append(generation_attempt(
        1, "initial", raw_response=response, parsed=True, question=question_text,
        sparql=sparql, validation=validation,
    ))

    if not run_base["accepted"]:
        category = validation_failure_category(validation)
        run_base["diagnostics"] = {
            "failure_category": category,
            "failure_reason": validation.get("message") or "Validation failed",
        }
        report_progress(progress, "repair", "Repairing generated SPARQL after validation failure", {
            "failure_category": category,
            "validation_message": validation.get("message"),
            "row_count": validation.get("row_count"),
        })
        repair_prompt = build_repair_prompt(prompt, question_text, sparql, validation, endpoint_used)
        run_base["generation"]["repair_attempted"] = True
        try:
            repair_response = call_openrouter(
                [
                    {"role": "system", "content": ENDPOINT_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                model,
                api_key,
            )
        except Exception as exc:
            message = safe_error_text(exc, api_key)
            run_base["generation"]["attempts"].append(generation_attempt(
                2, "repair", error=message,
            ))
            run_base["error"] = f"Repair attempt failed: {message}"
            run_base["diagnostics"] = {
                "failure_category": "Repair OpenRouter error",
                "failure_reason": message,
            }
        else:
            run_base["generation"]["raw_response"] = repair_response
            report_progress(progress, "parse", "Parsing repaired YAML from OpenRouter")
            repaired = parse_single_question(repair_response)
            if not repaired:
                error = "Repair response could not be parsed as one YAML question"
                run_base["generation"]["attempts"].append(generation_attempt(
                    2, "repair", raw_response=repair_response, error=error,
                ))
                run_base["error"] = error
                run_base["diagnostics"] = {
                    "failure_category": "Repair parse error",
                    "failure_reason": error,
                }
            else:
                repaired_entry = normalize_question_entry(repaired, 1)
                repaired_question = extract_question_text(repaired_entry)
                repaired_sparql = extract_sparql(repaired_entry)
                if not repaired_sparql:
                    error = "Repair response did not include SPARQL"
                    run_base["generation"]["attempts"].append(generation_attempt(
                        2, "repair", raw_response=repair_response, parsed=True,
                        question=repaired_question, error=error,
                    ))
                    run_base["error"] = error
                    run_base["diagnostics"] = {
                        "failure_category": "Repair missing SPARQL",
                        "failure_reason": error,
                    }
                else:
                    report_progress(progress, "validate", "Executing repaired SPARQL against the endpoint", {
                        "question": repaired_question,
                    })
                    repaired_validation = validate_sparql(
                        endpoint_used, repaired_sparql, timeout=timeout, row_limit=validation_limit,
                    )
                    run_base["question"] = repaired_question
                    run_base["sparql"] = repaired_sparql
                    run_base["validation"] = repaired_validation
                    run_base["endpoint"] = repaired_validation.get("endpoint") or endpoint_used
                    run_base["accepted"] = bool(repaired_validation.get("accepted"))
                    run_base["status"] = "accepted" if run_base["accepted"] else "rejected"
                    question_entry = repaired_entry
                    run_base["generation"]["attempts"].append(generation_attempt(
                        2, "repair", raw_response=repair_response, parsed=True,
                        question=repaired_question, sparql=repaired_sparql,
                        validation=repaired_validation,
                    ))
                    if run_base["accepted"]:
                        run_base["diagnostics"] = {
                            "failure_category": "Repaired validation failure",
                            "failure_reason": "Initial generated SPARQL failed validation; repaired SPARQL passed.",
                        }
                        run_base["error"] = ""
                    else:
                        repaired_category = validation_failure_category(repaired_validation)
                        run_base["diagnostics"] = {
                            "failure_category": repaired_category,
                            "failure_reason": repaired_validation.get("message") or "Repair validation failed",
                        }

    if run_base["accepted"]:
        report_progress(
            progress,
            "query_witness",
            "Retrieving concrete endpoint matches for query-subgraph visualization",
            {"row_limit": validation_limit},
        )
        try:
            witness = query_sparql_witness(
                run_base["endpoint"], run_base["sparql"],
                timeout=timeout, row_limit=validation_limit,
                answer_bindings=run_base["validation"].get("bindings") or [],
            )
        except Exception as exc:
            run_base["validation"]["witness_error"] = str(exc)
            report_progress(progress, "query_witness_error", "Query-subgraph witness retrieval failed", {
                "error": str(exc),
            })
        else:
            run_base["endpoint"] = witness.get("endpoint") or run_base["endpoint"]
            run_base["validation"].update({
                "witness_query": witness.get("query") or "",
                "witness_bindings": witness.get("bindings") or [],
                "witness_error": "",
            })
            report_progress(progress, "query_witness", "Concrete endpoint matches retrieved", {
                "binding_rows": len(run_base["validation"]["witness_bindings"]),
            })

    apply_question_metadata(question_entry, run_base, run_base["endpoint"], selected_examples, seed_entities)

    judge_model = judge_model or os.environ.get(JUDGE_MODEL_ENV) or model
    report_progress(progress, "judge", f"Running LLM-as-Judge evaluation with {judge_model}", {
        "model": judge_model,
    })
    run_base["llm_judge"] = judge_generated_run(run_base, judge_model, api_key)
    if run_base["llm_judge"].get("status") == "completed":
        report_progress(progress, "judge", "LLM-as-Judge evaluation completed", {
            "decision": run_base["llm_judge"].get("decision"),
            "overall_score": run_base["llm_judge"].get("overall_score"),
        })
    else:
        report_progress(progress, "judge_error", "LLM-as-Judge evaluation did not complete", {
            "message": run_base["llm_judge"].get("message") or "Judge output unavailable",
        })
    question_entry["llm_judge"] = run_base["llm_judge"]
    question_entry["validation"] = {
        "status": run_base["status"],
        "accepted": bool(run_base["validation"].get("accepted")),
        "message": run_base["validation"].get("message") or "",
        "row_count": run_base["validation"].get("row_count"),
        "bindings": run_base["validation"].get("bindings") or [],
        "witness_query": run_base["validation"].get("witness_query") or "",
        "witness_bindings": run_base["validation"].get("witness_bindings") or [],
        "witness_error": run_base["validation"].get("witness_error") or "",
    }

    if run_base["accepted"]:
        report_progress(progress, "persist", "Writing validation-passed question to local generated YAML")
        out_dir = dataset_dir(root, dataset) / "generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        out_path = out_dir / f"demo_run_{dataset}_{scope}_{timestamp}_{uuid.uuid4().hex[:6]}.yml"
        write_generated_questions(out_path, cfg, run_base["endpoint"], model, [question_entry])
        run_base["output"] = relative_to_root(out_path, root)

    report_progress(
        progress,
        "accepted" if run_base["accepted"] else "rejected",
        "Validation passed" if run_base["accepted"] else (run_base["validation"].get("message") or "Validation failed"),
        {
            "row_count": run_base["validation"].get("row_count"),
            "new_triples": run_base["kg_delta"].get("new_triples"),
        },
    )
    return result(fresh)


def openrouter_api_key(root: Path = ROOT) -> str:
    value = os.environ.get(OPENROUTER_API_KEY_ENV)
    if value:
        return value
    env_path = root / ".env"
    if not env_path.exists():
        return ""
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == OPENROUTER_API_KEY_ENV and value.strip().strip("'\""):
            return value.strip().strip("'\"")
    return ""


def openrouter_available(root: Path = ROOT) -> bool:
    return bool(openrouter_api_key(root))

