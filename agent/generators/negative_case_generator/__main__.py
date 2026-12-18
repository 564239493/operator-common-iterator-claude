# -*- coding: UTF-8 -*-
"""CLI entry: ``python -m agent.generators.negative_case_generator``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.negative_case_generator import (  # noqa: E402
    generate_negative_cases,
    list_platforms,
)


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(
        description=(
            "Generate exception (constraint-violating) cases for one platform "
            "by mutating valid base cases."
        )
    )
    parser.add_argument("--constraints", required=True, help="path to constraints.json")
    parser.add_argument(
        "--platform",
        default=None,
        help="platform bucket name; required when the file contains several platforms",
    )
    parser.add_argument(
        "--list-platforms",
        action="store_true",
        help="only print the platform buckets in the constraints file and exit",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory (default: output/negative/<operator>_<platform>)",
    )
    parser.add_argument("--base-count", type=int, default=5,
                        help="number of valid base cases generated first (default 5)")
    parser.add_argument("--base-cases", default=None,
                        help="path to existing positive cases JSON produced in the same task; "
                             "if omitted, base cases are generated on the fly")
    parser.add_argument("--per-rule", type=int, default=1,
                        help="negative cases per rule (default 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-candidates", type=int, default=300,
                        help="max mutation candidates tried per rule (default 300)")
    parser.add_argument("--limit-rules", type=int, default=None,
                        help="only process the first N rules (debug / smoke tests)")
    parser.add_argument("--dry-run", action="store_true",
                        help="only write the rule inventory, do not generate cases")
    parser.add_argument("--no-save-base-cases", action="store_true",
                        help="do not write base_cases.json")
    args = parser.parse_args()

    try:
        raw = json.loads(Path(args.constraints).read_text(encoding="utf-8"))
    except Exception as exc:
        print("failed to read constraints: %s" % exc, file=sys.stderr)
        return 2

    if args.list_platforms:
        print(json.dumps(list_platforms(raw), ensure_ascii=False, indent=2))
        return 0

    if args.base_count < 1 or args.per_rule < 1 or args.max_candidates < 1:
        print("base-count / per-rule / max-candidates must be >= 1", file=sys.stderr)
        return 2

    try:
        summary = generate_negative_cases(
            raw,
            platform=args.platform,
            out_dir=args.out_dir,
            base_count=args.base_count,
            per_rule=args.per_rule,
            seed=args.seed,
            max_candidates=args.max_candidates,
            limit_rules=args.limit_rules,
            dry_run=args.dry_run,
            save_base_cases=not args.no_save_base_cases,
            base_cases=args.base_cases,
        )
    except ValueError as exc:
        print("invalid input: %s" % exc, file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print("generation failed: %s" % exc, file=sys.stderr)
        return 3

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    if not args.dry_run and summary.get("cases_total", 0) == 0:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
