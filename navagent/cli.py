"""Command-line interface.

    python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." \
        --out result.json [--session session.json]

Exit code 0 whenever a result file was written (including infeasible and error
results), 1 if the result file itself could not be written.
"""
from __future__ import annotations

import argparse
import sys

from .agent.loop import run_request
from .config import PROVIDERS, load_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="LLM agent that plans validated drone routes through a 3D scene.",
    )
    p.add_argument("--scene", help="scene JSON file (its folder also holds the other cases, e.g. case_b.json)")
    p.add_argument("--request", help="natural-language request")
    p.add_argument("--out", required=True, help="where to write result.json")
    p.add_argument("--session", help="session file that keeps constraints and routes between calls")
    p.add_argument("--log-dir", default="logs", help="folder for the JSONL run log (default: logs)")
    p.add_argument("--provider", choices=PROVIDERS, help="override LLM_PROVIDER for this run")
    p.add_argument("--quiet", action="store_true", help="do not print the summary line")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(provider_override=args.provider)
    try:
        result = run_request(
            scene_path=args.scene,
            request=args.request,
            out_path=args.out,
            session_path=args.session,
            settings=settings,
            log_dir=args.log_dir,
        )
    except OSError as exc:
        print(f"error: could not write {args.out}: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        rec = result.get("recommended_route_id")
        extra = ""
        if rec and result.get("routes"):
            r1 = result["routes"][0]
            extra = f" -> {rec}: {r1['length_m']} m, clearance {r1['min_clearance_m']} m"
        print(
            f"[{result['status']}] {len(result.get('routes', []))} route(s), {result['attempts']} attempt(s)"
            f"{extra}. Result: {args.out}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
