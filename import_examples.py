#!/usr/bin/env python3
"""Import spex Turtle question-SPARQL examples into seed_questions.yml.

Each input file describes an executable example with a natural-language
question, a SPARQL query, and an optional target endpoint. The importer converts
these files to BootSPARQL's local question YAML format.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("Install PyYAML: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

try:
    from rdflib import BNode, Graph, URIRef
    from rdflib.namespace import RDFS
except ImportError:
    print("Install rdflib: pip install rdflib", file=sys.stderr)
    sys.exit(1)


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
DATASET_CONFIG_SUFFIX = ".dataset.yml"

SH = "http://www.w3.org/ns/shacl#"
SCHEMA = "https://schema.org/"
SPEX = "https://purl.expasy.org/sparql-examples/ontology#"
DCTERMS = "http://purl.org/dc/terms/"
DC = "http://purl.org/dc/elements/1.1/"

RDF_QUERY_PREDICATES = [
    (URIRef(SH + "select"), "SELECT"),
    (URIRef(SH + "ask"), "ASK"),
    (URIRef(SH + "construct"), "CONSTRUCT"),
    (URIRef(SPEX + "describe"), "DESCRIBE"),
]

FEATURE_KEYWORDS = [
    ("COUNT", r"\bCOUNT\s*\("),
    ("DISTINCT", r"\bDISTINCT\b"),
    ("FILTER", r"\bFILTER\b"),
    ("OPTIONAL", r"\bOPTIONAL\b"),
    ("SERVICE", r"\bSERVICE\b"),
    ("UNION", r"\bUNION\b"),
    ("VALUES", r"\bVALUES\b"),
    ("BIND", r"\bBIND\b"),
    ("GROUP BY", r"\bGROUP\s+BY\b"),
    ("ORDER BY", r"\bORDER\s+BY\b"),
    ("LIMIT", r"\bLIMIT\b"),
    ("OFFSET", r"\bOFFSET\b"),
    ("MINUS", r"\bMINUS\b"),
    ("REGEX", r"\bREGEX\s*\("),
]

TERM_RE = r"(?:[A-Za-z_][\w-]*|):[A-Za-z_][\w.-]*"


class LiteralString(str):
    """Marker so PyYAML writes SPARQL using block scalars."""


def _literal_representer(dumper: yaml.Dumper, data: LiteralString):
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


yaml.SafeDumper.add_representer(LiteralString, _literal_representer)


def dataset_config_path(dataset_dir: Path) -> Path | None:
    legacy = dataset_dir / "dataset.yml"
    if legacy.exists():
        return legacy
    central = DATASETS / f"{dataset_dir.name}{DATASET_CONFIG_SUFFIX}"
    if central.exists():
        return central
    return None


def resolve_dataset_dir(name_or_path: str) -> Path | None:
    p = Path(name_or_path).expanduser()
    if p.is_file() and p.name.endswith(DATASET_CONFIG_SUFFIX):
        return p.parent / p.name[: -len(DATASET_CONFIG_SUFFIX)]
    if p.exists() and dataset_config_path(p):
        return p
    cand = DATASETS / name_or_path
    if dataset_config_path(cand):
        return cand
    return None


def load_config(dataset_dir: Path) -> dict:
    cfg_path = dataset_config_path(dataset_dir)
    if cfg_path is None:
        raise FileNotFoundError(f"No dataset config found for {dataset_dir}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path} must be a YAML mapping")
    return cfg


def resolve_path(path: str | Path, base: Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (base / p)


def language_text(graph: Graph, subject, predicate: URIRef) -> str:
    values = list(graph.objects(subject, predicate))
    if not values:
        return ""
    for value in values:
        if getattr(value, "language", None) == "en":
            return " ".join(str(value).split())
    return " ".join(str(values[0]).split())


def literal_values(graph: Graph, subject, predicate: URIRef) -> list[str]:
    out: list[str] = []
    for value in graph.objects(subject, predicate):
        text = " ".join(str(value).split())
        if text and text not in out:
            out.append(text)
    return out


def split_keywords(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        parts = [p.strip() for p in re.split(r"[,;]", value) if p.strip()]
        for part in parts or [value]:
            if part not in out:
                out.append(part)
    return out


def object_to_endpoint(graph: Graph, obj) -> str:
    if isinstance(obj, URIRef):
        return str(obj)
    if isinstance(obj, BNode):
        for pred in (URIRef(SCHEMA + "target"), URIRef(SCHEMA + "url")):
            for value in graph.objects(obj, pred):
                if isinstance(value, URIRef):
                    return str(value)
                text = str(value).strip()
                if text:
                    return text
    text = str(obj).strip()
    return text


def endpoint_values(graph: Graph, subject, predicate: URIRef) -> list[str]:
    out: list[str] = []
    for obj in graph.objects(subject, predicate):
        endpoint = object_to_endpoint(graph, obj)
        if endpoint and endpoint not in out:
            out.append(endpoint)
    return out


def query_entries(graph: Graph) -> list[tuple[object, str, str]]:
    entries: list[tuple[object, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for predicate, query_type in RDF_QUERY_PREDICATES:
        for subject, _, query in graph.triples((None, predicate, None)):
            text = normalize_sparql(str(query))
            key = (str(subject), query_type)
            if text and key not in seen:
                entries.append((subject, query_type, text))
                seen.add(key)
    return entries


def normalize_sparql(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").strip()


def sparql_features(query_type: str, sparql: str, federated: bool) -> list[str]:
    features = [query_type]
    upper = sparql.upper()
    for name, pattern in FEATURE_KEYWORDS:
        if re.search(pattern, upper):
            features.append(name)
    if federated and "FEDERATED" not in features:
        features.append("FEDERATED")
    return features


def strip_prefix_and_comments(sparql: str) -> str:
    lines: list[str] = []
    for raw_line in sparql.splitlines():
        if re.match(r"^\s*(PREFIX|BASE)\b", raw_line, flags=re.I):
            continue
        line = re.sub(r"<[^>]*>", "<IRI>", raw_line)
        line = re.sub(r'"""[\s\S]*?"""', '""', line)
        line = re.sub(r"'''[\s\S]*?'''", "''", line)
        line = re.sub(r'"(?:[^"\\]|\\.)*"', '""', line)
        line = re.sub(r"'(?:[^'\\]|\\.)*'", "''", line)
        if "#" in line:
            line = line.split("#", 1)[0]
        lines.append(line)
    return "\n".join(lines)


def ordered_unique(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def infer_used_terms(sparql: str) -> tuple[list[str], list[str]]:
    """Best-effort class/property inference from SPARQL text."""
    clean = strip_prefix_and_comments(sparql)
    classes: list[str] = []
    for pattern in (
        rf"(?:^|[\s;(])a\s+({TERM_RE})\b",
        rf"\brdf:type\s+({TERM_RE})\b",
        rf"\brdfs:subClassOf\+?\s+({TERM_RE})\b",
    ):
        classes.extend(re.findall(pattern, clean, flags=re.I | re.M))

    path_re = rf"\^?{TERM_RE}[+*?]?(?:\s*[/|]\s*\^?{TERM_RE}[+*?]?)*"
    properties: list[str] = []
    values_depth = 0
    for line in clean.splitlines():
        if values_depth:
            values_depth += line.count("{") - line.count("}")
            values_depth = max(values_depth, 0)
            continue
        if re.search(r"\bVALUES\b", line, flags=re.I):
            values_depth = max(line.count("{") - line.count("}"), 0)
            continue
        if re.match(r"^\s*(SELECT|ASK|CONSTRUCT|DESCRIBE|WHERE|FILTER|BIND|VALUES|SERVICE|GROUP|ORDER|LIMIT|OFFSET)\b", line, flags=re.I):
            continue
        paths = []
        paths.extend(re.findall(rf"(?:^|[{{.])\s*(?:\?\w+|<IRI>)\s+({path_re})(?=\s|;|,|\[|\{{)", line))
        paths.extend(re.findall(rf";\s*({path_re})(?=\s|;|,|\[|\{{)", line))
        paths.extend(re.findall(rf"^\s*({path_re})(?=\s|;|,|\[|\{{)", line))
        for path in paths:
            for term in re.findall(TERM_RE, path):
                properties.append(term)

    class_terms = ordered_unique(classes)
    property_terms = [p for p in ordered_unique(properties) if p not in class_terms]
    return class_terms, property_terms


def service_endpoints(sparql: str) -> list[str]:
    endpoints: list[str] = []
    for endpoint in re.findall(r"\bSERVICE\s+<([^>]+)>", sparql, flags=re.I):
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


def relative_source_path(path: Path, dataset_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(dataset_dir.resolve()))
    except ValueError:
        try:
            return str(path.resolve().relative_to(ROOT))
        except ValueError:
            return str(path)


def entry_id(id_prefix: str, source_root: Path, path: Path) -> str:
    rel = path.relative_to(source_root)
    suffix = str(rel.with_suffix(""))
    return f"{id_prefix}:{suffix}"


def extract_file(path: Path, source_root: Path, dataset_dir: Path, id_prefix: str) -> tuple[list[dict], list[str]]:
    graph = Graph()
    try:
        graph.parse(str(path), format="turtle")
    except Exception as exc:
        return [], [f"{path}: parse error: {str(exc).splitlines()[0]}"]

    examples: list[dict] = []
    skipped: list[str] = []
    entries = query_entries(graph)
    if not entries:
        return [], [f"{path}: no supported query predicate"]

    for subject, query_type, sparql in entries:
        question = language_text(graph, subject, RDFS.comment)
        if not question:
            skipped.append(f"{path}: missing rdfs:comment")
            continue
        endpoints = endpoint_values(graph, subject, URIRef(SCHEMA + "target"))
        federates_with = endpoint_values(graph, subject, URIRef(SPEX + "federatesWith"))
        for endpoint in service_endpoints(sparql):
            if endpoint not in federates_with and endpoint not in endpoints:
                federates_with.append(endpoint)
        endpoint = "; ".join(endpoints)
        federated = bool(federates_with or re.search(r"\bSERVICE\b", sparql, flags=re.I))
        classes, properties = infer_used_terms(sparql)
        tags = split_keywords(literal_values(graph, subject, URIRef(SCHEMA + "keywords")))
        licenses = endpoint_values(graph, subject, URIRef(DCTERMS + "license"))
        creators = literal_values(graph, subject, URIRef(DC + "creator")) + literal_values(graph, subject, URIRef(SCHEMA + "creator"))

        item = {
            "id": entry_id(id_prefix, source_root, path),
            "question": {"en": question},
            "features": sparql_features(query_type, sparql, federated),
            "classes": classes,
            "properties": properties,
            "endpoint": endpoint,
            "federated": federated,
        }
        if len(endpoints) > 1:
            item["endpoints"] = endpoints
        if federates_with:
            item["federates_with"] = federates_with
        if tags:
            item["tags"] = tags
        if licenses:
            item["license"] = licenses[0] if len(licenses) == 1 else licenses
        if creators:
            item["creator"] = creators[0] if len(creators) == 1 else creators
        item["source"] = {
            "file": relative_source_path(path, dataset_dir),
            "iri": str(subject),
        }
        item["query"] = {"sparql": LiteralString(sparql)}
        examples.append(item)
    return examples, skipped


def dataset_meta(cfg: dict, dataset_name: str, source: Path) -> dict:
    meta = {
        "id": cfg.get("id") or cfg.get("source_repo") or dataset_name,
        "name": cfg.get("name") or dataset_name,
        "kind": cfg.get("kind") or "endpoint",
        "source_repo": cfg.get("source_repo", ""),
        "source_path": str(source),
    }
    endpoint = cfg.get("endpoint")
    if isinstance(endpoint, dict):
        meta["endpoint"] = endpoint
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Import spex Turtle examples into a dataset seed_questions.yml")
    parser.add_argument("--dataset", required=True, help="Dataset name under datasets/, or a dataset directory")
    parser.add_argument("--source", type=Path, default=None,
                        help="Directory of .ttl example files (default: dataset import.source_path or examples/source/examples)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output YAML path (default: dataset seed_questions path)")
    parser.add_argument("--id-prefix", default=None,
                        help="Stable ID prefix for imported entries (default: dataset name)")
    parser.add_argument("--dry-run", action="store_true", help="Parse and report, but do not write output")
    args = parser.parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset)
    if dataset_dir is None:
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)
    cfg = load_config(dataset_dir)
    dataset_name = cfg.get("name") or dataset_dir.name

    if args.source is not None:
        source = resolve_path(args.source, Path.cwd())
    else:
        import_cfg = cfg.get("import") if isinstance(cfg.get("import"), dict) else {}
        source_path = import_cfg.get("source_path") or cfg.get("examples_path") or "examples/source/examples"
        source = resolve_path(source_path, dataset_dir)
    source = source.resolve()
    if not source.is_dir():
        print(f"Source directory not found: {source}", file=sys.stderr)
        sys.exit(1)

    output = args.output
    if output is None:
        output = dataset_dir / (cfg.get("seed_questions") or "seed_questions.yml")
    else:
        output = resolve_path(output, Path.cwd())

    id_prefix = args.id_prefix or dataset_name
    ttl_files = sorted(source.rglob("*.ttl"))
    questions: list[dict] = []
    skipped: list[str] = []
    for path in ttl_files:
        extracted, file_skips = extract_file(path, source, dataset_dir, id_prefix)
        questions.extend(extracted)
        skipped.extend(file_skips)

    data = {
        "dataset": dataset_meta(cfg, dataset_name, source),
        "questions": questions,
    }

    print(f"Dataset: {dataset_name}", file=sys.stderr)
    print(f"Source: {source}", file=sys.stderr)
    print(f"TTL files scanned: {len(ttl_files)}", file=sys.stderr)
    print(f"Questions imported: {len(questions)}", file=sys.stderr)
    print(f"Skipped/malformed: {len(skipped)}", file=sys.stderr)
    for reason in skipped[:20]:
        print(f"  - {reason}", file=sys.stderr)
    if len(skipped) > 20:
        print(f"  ... {len(skipped) - 20} more", file=sys.stderr)

    if args.dry_run:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write("# yamllint disable rule:line-length\n---\n")
        yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)
    print(f"Wrote {len(questions)} question(s) to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
