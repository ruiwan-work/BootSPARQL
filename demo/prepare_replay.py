"""Build a local session snapshot for the BootSPARQL UI.

Snapshots are written under ``datasets/<name>/demo/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import services


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare local replay JSON for the demo UI")
    parser.add_argument("--dataset", required=True, help="Endpoint dataset name")
    parser.add_argument("--scope", default=services.DEFAULT_SCOPE,
                        help="Endpoint scope (default: default)")
    parser.add_argument("--max-edges", type=int, default=120,
                        help="Maximum graph edges serialized for the UI")
    parser.add_argument("--max-questions", type=int, default=25,
                        help="Maximum generated question cards serialized")
    parser.add_argument("--out", default="",
                        help="Output JSON path. Defaults to datasets/<dataset>/demo/replay[_scope].json")
    args = parser.parse_args(argv)

    try:
        payload = services.build_replay_payload(
            dataset=args.dataset,
            scope=args.scope,
            max_edges=args.max_edges,
            max_questions=args.max_questions,
        )
        out_path = Path(args.out).expanduser() if args.out else services.replay_path(
            services.ROOT,
            args.dataset,
            args.scope,
        )
        services.write_replay_payload(payload, out_path)
    except services.DemoError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Wrote replay artifact: {services.relative_to_root(out_path)}")
    print(f"Dataset: {payload['dataset']['name']} | scope: {payload['dataset']['scope']}")
    print(f"Graph: {payload['graph']['stats']['triples']} triples, {payload['graph']['stats']['shown_edges']} shown edges")
    print(f"Questions: {len(payload['questions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
