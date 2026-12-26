"""Command line.

    navagent                                   open the app in the browser
    navagent plan SCENE "REQUEST" [--out FILE]  plan once, without the app
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from . import __version__
from .agent import run_request
from .config import PROVIDERS, load_settings
from .flight import clock


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="navagent", description="Plan drone routes through 3D scenes in plain language.")
    p.add_argument("--version", action="version", version=f"navagent {__version__}")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("serve", help="run the app (default)")
    s.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    s.add_argument("--port", type=int, help="port (default: the first free one from 8765)")
    s.add_argument("--scenes", type=Path, help="scene folder (default: ~/.navagent/scenes)")
    s.add_argument("--provider", choices=PROVIDERS, help="override LLM_PROVIDER")
    s.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    r = sub.add_parser("plan", help="plan one request and print the result")
    r.add_argument("scene", help="scene JSON file; requests can name other scenes in its folder")
    r.add_argument("request", nargs="?", default="Find three routes and recommend the shortest.",
                   help="what to do, in plain language")
    r.add_argument("--session", help="file that keeps constraints and routes between calls")
    r.add_argument("--out", help="write the full result as JSON to this file")
    r.add_argument("--json", action="store_true", help="print the full result as JSON")
    r.add_argument("--log-dir", help="write a JSONL event log to this folder")
    r.add_argument("--provider", choices=PROVIDERS, help="override LLM_PROVIDER")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (argv[0].startswith("--") and argv[0] not in ("--version", "--help")):
        argv = ["serve", *argv]
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # scene names may not fit a legacy console code page
    return _serve(args) if args.command == "serve" else _plan(args)


def _serve(args: argparse.Namespace) -> int:
    from .server import LOOPBACK, create_app

    settings = load_settings(provider_override=args.provider)
    try:
        app = create_app(args.host, 8765 if args.port is None else args.port, scenes=args.scenes, settings=settings,
                         tries=20 if args.port is None else 1)
    except OSError as exc:
        print(f"error: could not start on {args.host}: {exc}", file=sys.stderr)
        return 1
    print(f"NavAgent is running at {app.url} (press Ctrl+C to stop)", flush=True)
    if args.host not in LOOPBACK:
        print("warning: anyone who can reach this address can use the app and change its scenes", file=sys.stderr)
    if not args.no_browser:
        webbrowser.open(app.url)
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.server_close()
    return 0


def _plan(args: argparse.Namespace) -> int:
    """Exit code 0 when the request was answered (also when no route exists), 1 on an error."""
    try:
        result = run_request(
            scene_path=args.scene,
            request=args.request,
            out_path=args.out,
            session_path=args.session,
            settings=load_settings(provider_override=args.provider),
            log_dir=args.log_dir,
        )
    except OSError as exc:
        print(f"error: could not write the result: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    elif result["status"] == "error":
        print(f"error: {result['error']['message']}", file=sys.stderr)
    else:
        print(_summary(result))
    return 1 if result["status"] == "error" else 0


def _summary(result: dict) -> str:
    lines = []
    if result["routes"]:
        lines.append(f"{'':2}{'route':6} {'length':>10} {'clearance':>10} {'time':>12}  path")
        for r in result["routes"]:
            mark = "*" if r["id"] == result["recommended_route_id"] else " "
            lines.append(f"{mark:2}{r['id']:6} {r['length_m']:>8.2f} m {r['min_clearance_m']:>8.2f} m {clock(r['duration_s']):>12}  {r['passes']}")
        lines.append("")
    lines.append(result["explanation"])
    lines += [f"Note: {n}" for n in result.get("notes", [])]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
