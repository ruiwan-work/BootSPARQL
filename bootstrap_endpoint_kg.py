#!/usr/bin/env python3
"""Bootstrap a local RDF cache for endpoint datasets.

This script executes imported seed queries, finds concrete result IRIs, fetches
bounded one-hop neighborhoods from the configured endpoint, and merges the
triples into ``datasets/<name>/kg/bootstrap.ttl``.

Use ``--dry-run`` to inspect selected queries and output paths without endpoint
calls or writes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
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
    from rdflib import Graph
except ImportError:
    print("Install rdflib: pip install rdflib", file=sys.stderr)
    sys.exit(1)

from generate_endpoint_questions import (
    EndpointQueryError,
    endpoint_candidates,
    filter_entries_by_endpoint,
    endpoint_for_anchor,
    endpoint_values,
    execute_endpoint_sparql,
    extract_question_text,
    extract_sparql,
    first_query_keyword,
    load_questions,
)
from generate_questions import load_dataset_config, resolve_dataset_dir


ROOT = Path(__file__).resolve().parent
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


def format_for_path(path: Path) -> str:
    return RDF_FORMATS_BY_SUFFIX.get(path.suffix.lower(), "turtle")


def safe_sparql_iri(value: str) -> str | None:
    value = value.strip()
    if not HTTP_IRI_RE.match(value):
        return None
    return f"<{value}>"


def anchor_candidates(pool: list[dict], cfg: dict, include_federated: bool) -> list[dict]:
    candidates: list[dict] = []
    for entry in pool:
        if not extract_sparql(entry) or not extract_question_text(entry):
            continue
        if not endpoint_values(entry, cfg):
            continue
        if entry.get("federated") and not include_federated:
            continue
        candidates.append(entry)
    return candidates


def select_anchors(pool: list[dict], cfg: dict, rng: random.Random,
                   context_ids: list[str], max_anchors: int,
                   include_federated: bool) -> list[dict]:
    def apply_anchor_limit(entries: list[dict]) -> list[dict]:
        if max_anchors <= 0:
            return entries
        return entries[:max_anchors]

    if context_ids:
        by_id = {str(entry.get("id")): entry for entry in pool}
        selected: list[dict] = []
        missing: list[str] = []
        for context_id in context_ids:
            entry = by_id.get(context_id)
            if entry is None:
                missing.append(context_id)
            elif not extract_sparql(entry) or not endpoint_values(entry, cfg):
                missing.append(context_id)
            else:
                selected.append(entry)
        if missing:
            raise ValueError(f"No usable seed question for id(s): {', '.join(missing)}")
        return apply_anchor_limit(selected)

    candidates = anchor_candidates(pool, cfg, include_federated)
    if not candidates:
        raise ValueError("No usable endpoint seed questions")
    candidates = list(candidates)
    rng.shuffle(candidates)
    return apply_anchor_limit(candidates)


def binding_iri_values(bindings: Any, limit: int) -> list[str]:
    if not isinstance(bindings, list):
        return []
    out: list[str] = []
    for row in bindings:
        if not isinstance(row, dict):
            continue
        for value in row.values():
            if not isinstance(value, dict):
                continue
            if value.get("type") != "uri":
                continue
            iri = str(value.get("value") or "").strip()
            if safe_sparql_iri(iri) is None:
                continue
            if iri not in out:
                out.append(iri)
                if len(out) >= limit:
                    return out
    return out


def build_construct_query(iri: str, per_iri_limit: int, include_labels: bool) -> str:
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
LIMIT {per_iri_limit}
"""


def request_endpoint_rdf(endpoint: str, sparql: str, timeout: int, method: str) -> tuple[bytes, str]:
    encoded = urllib.parse.urlencode({"query": sparql, "format": "text/turtle"})
    headers = {
        "Accept": "text/turtle, application/rdf+xml;q=0.8, application/n-triples;q=0.7, */*;q=0.1",
        "User-Agent": "BootSPARQL/bootstrap-endpoint-kg",
    }
    if method == "GET":
        separator = "&" if "?" in endpoint else "?"
        req = urllib.request.Request(f"{endpoint}{separator}{encoded}", headers=headers, method="GET")
    else:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(endpoint, data=encoded.encode("utf-8"), headers=headers, method="POST")

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers.get("content-type", "")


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


def load_existing_graph(path: Path) -> Graph:
    graph = Graph()
    if path.exists():
        graph.parse(str(path), format=format_for_path(path))
    return graph


def merge_graph(target: Graph, source: Graph) -> int:
    before = len(target)
    for triple in source:
        target.add(triple)
    return len(target) - before


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"runs": []}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {"runs": []}
    runs = data.get("runs")
    if not isinstance(runs, list):
        data["runs"] = []
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap a local RDF cache from endpoint seed examples")
    parser.add_argument("--dataset", required=True,
                        help="Endpoint dataset name, data directory, or <name>.dataset.yml config")
    parser.add_argument("--max-anchors", type=int, default=0,
                        help="Maximum seed questions to use as bootstrap anchors (0 = all usable examples)")
    parser.add_argument("--context-example-id", action="append", default=[],
                        help="Use a specific imported seed question id; may be passed multiple times")
    parser.add_argument("--include-federated-context", dest="include_federated_context", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--exclude-federated-context", dest="include_federated_context", action="store_false",
                        help="Skip federated imported queries as bootstrap anchors")
    parser.set_defaults(include_federated_context=True)
    parser.add_argument("--endpoint", default="", help="Override endpoint URL for all anchors")
    parser.add_argument("--endpoint-filter", default="",
                        help="Restrict bootstrap anchors to imported examples targeting this endpoint")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for anchor selection")
    parser.add_argument("--timeout", type=int, default=30, help="Endpoint HTTP timeout in seconds")
    parser.add_argument("--anchor-result-limit", type=int, default=10,
                        help="LIMIT appended to anchor SELECT queries when no LIMIT is present")
    parser.add_argument("--iris-per-anchor", type=int, default=5,
                        help="Maximum result IRIs expanded per anchor")
    parser.add_argument("--per-iri-limit", type=int, default=40,
                        help="LIMIT for each one-hop CONSTRUCT query")
    parser.add_argument("--no-labels", action="store_true",
                        help="Do not request rdfs:label triples for neighboring resources")
    parser.add_argument("--out", default="kg/bootstrap.ttl",
                        help="Output RDF path, relative to dataset dir unless absolute")
    parser.add_argument("--manifest", default="",
                        help="Manifest YAML path (default: alongside output as bootstrap_manifest.yml)")
    parser.add_argument("--checkpoint-every", type=int, default=1, metavar="N",
                        help="Serialize the bootstrap RDF cache after every N anchors (0 = final write only)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show anchors and output paths without endpoint calls or writes")
    args = parser.parse_args()

    if args.max_anchors < 0:
        print("--max-anchors must be non-negative", file=sys.stderr)
        sys.exit(1)
    if args.checkpoint_every < 0:
        print("--checkpoint-every must be non-negative", file=sys.stderr)
        sys.exit(1)
    if args.anchor_result_limit < 1 or args.iris_per_anchor < 1 or args.per_iri_limit < 1:
        print("--anchor-result-limit, --iris-per-anchor, and --per-iri-limit must be at least 1", file=sys.stderr)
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
    if args.endpoint_filter:
        seed_pool = filter_entries_by_endpoint(seed_pool, args.endpoint_filter)
        if not seed_pool:
            print(f"No imported seed questions target endpoint: {args.endpoint_filter}", file=sys.stderr)
            sys.exit(1)

    rng = random.Random(args.seed)
    try:
        anchors = select_anchors(
            seed_pool,
            cfg,
            rng,
            args.context_example_id,
            args.max_anchors,
            args.include_federated_context,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.out).expanduser()
    if not out_path.is_absolute():
        out_path = dataset_dir / out_path
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser()
    else:
        manifest_path = out_path.with_name("bootstrap_manifest.yml")
    if args.manifest and not manifest_path.is_absolute():
        manifest_path = dataset_dir / manifest_path

    if args.dry_run:
        print(f"Dataset: {name}")
        print(f"Data dir: {dataset_dir}")
        if args.endpoint_filter:
            print(f"Endpoint filter: {args.endpoint_filter}")
        print(f"Output RDF: {out_path}")
        print(f"Manifest: {manifest_path}")
        print("Selected anchors:")
        for anchor in anchors:
            endpoint = endpoint_for_anchor(anchor, cfg, args.endpoint or None)
            print(f"  - {anchor.get('id')} | endpoint={endpoint} | federated={bool(anchor.get('federated'))}")
        print("Dry run only: no endpoint calls and no files written.")
        return

    graph = load_existing_graph(out_path)
    triples_before = len(graph)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H-%M-%S"),
        "dataset": name,
        "output": str(out_path),
        "anchors": [],
        "triples_before": triples_before,
    }

    def checkpoint(anchor_index: int) -> None:
        if args.checkpoint_every and anchor_index % args.checkpoint_every == 0:
            graph.serialize(destination=str(out_path), format=format_for_path(out_path))
            print(
                f"[checkpoint] Wrote {len(graph)} total triple(s) after {anchor_index}/{len(anchors)} anchor(s).",
                file=sys.stderr,
            )

    for anchor_index, anchor in enumerate(anchors, start=1):
        anchor_id = str(anchor.get("id") or "")
        endpoint = endpoint_for_anchor(anchor, cfg, args.endpoint or None)
        sparql = extract_sparql(anchor)
        keyword = first_query_keyword(sparql)
        anchor_record = {
            "id": anchor_id,
            "question": extract_question_text(anchor),
            "endpoint": endpoint,
            "query_type": keyword,
            "iris": [],
            "new_triples": 0,
        }
        run["anchors"].append(anchor_record)

        if keyword != "SELECT":
            print(f"[{anchor_id}] Skipped: only SELECT anchor queries can produce result IRIs.", file=sys.stderr)
            anchor_record["skipped"] = "non-SELECT anchor"
            checkpoint(anchor_index)
            continue

        print(f"[{anchor_id}] Running anchor query...", file=sys.stderr)
        ok, result, endpoint_used = execute_endpoint_sparql(endpoint, sparql, args.timeout, args.anchor_result_limit)
        anchor_record["endpoint_used"] = endpoint_used
        if not ok:
            print(f"[{anchor_id}] Anchor query failed: {result}", file=sys.stderr)
            anchor_record["error"] = str(result)
            checkpoint(anchor_index)
            continue
        iris = binding_iri_values(result, args.iris_per_anchor)
        anchor_record["iris"] = iris
        if not iris:
            print(f"[{anchor_id}] No HTTP IRIs found in anchor results.", file=sys.stderr)
            checkpoint(anchor_index)
            continue

        for iri in iris:
            print(f"[{anchor_id}] Expanding {iri}", file=sys.stderr)
            construct = build_construct_query(iri, args.per_iri_limit, include_labels=not args.no_labels)
            try:
                subgraph, graph_endpoint = query_endpoint_graph(endpoint_used, construct, args.timeout)
            except EndpointQueryError as exc:
                print(f"[{anchor_id}] Graph query failed for {iri}: {exc}", file=sys.stderr)
                anchor_record.setdefault("iri_errors", []).append({"iri": iri, "error": str(exc)})
                continue
            added = merge_graph(graph, subgraph)
            anchor_record["new_triples"] += added
            anchor_record.setdefault("expanded", []).append(
                {"iri": iri, "endpoint": graph_endpoint, "triples_returned": len(subgraph), "new_triples": added}
            )

        checkpoint(anchor_index)

    triples_after = len(graph)
    run["triples_after"] = triples_after
    run["new_triples"] = triples_after - triples_before

    graph.serialize(destination=str(out_path), format=format_for_path(out_path))

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    manifest.setdefault("dataset", name)
    manifest.setdefault("output", str(out_path))
    manifest.setdefault("runs", []).append(run)
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, default_flow_style=False, allow_unicode=True, sort_keys=False, width=120)

    print(f"Wrote {triples_after} total triple(s) to {out_path}", file=sys.stderr)
    print(f"New triples this run: {triples_after - triples_before}", file=sys.stderr)
    print(f"Manifest: {manifest_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
