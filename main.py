#!/usr/bin/env python3
"""
main.py — Main CLI and Server Launcher for CASCADE Multi-Agent Swarm.
"""

import argparse
import sys
import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


import os

def main():
    parser = argparse.ArgumentParser(description="CASCADE Multi-Agent Swarm & Streaming API")
    parser.add_argument("--mode", choices=["api", "swarm"], default="api", help="Launch mode: 'api' for web server & dashboard, 'swarm' for CLI swarm")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host for API server")
    parser.add_argument("--port", type=int, default=8000, help="Port for API server")
    parser.add_argument("--interval", "--oracle-interval", "-i", type=int, default=None, help="Oracle tick interval in seconds (default: 10)")
    parser.add_argument("--undertaker-interval", type=int, default=None, help="Undertaker interval in seconds (default: 15)")
    parser.add_argument("--vulture-interval", type=int, default=None, help="Vulture interval in seconds (default: 15)")
    parser.add_argument("--general-interval", type=int, default=None, help="General interval in seconds (default: 15)")
    parser.add_argument("--oracle-mode", choices=["live", "mock"], default=None, help="Oracle mode: 'live' or 'mock'")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLMs")
    args = parser.parse_args()

    # Propagate configuration to environment variables
    if args.interval is not None:
        os.environ["ORACLE_INTERVAL"] = str(args.interval)
    if args.undertaker_interval is not None:
        os.environ["UNDERTAKER_INTERVAL"] = str(args.undertaker_interval)
    if args.vulture_interval is not None:
        os.environ["VULTURE_INTERVAL"] = str(args.vulture_interval)
    if args.general_interval is not None:
        os.environ["GENERAL_INTERVAL"] = str(args.general_interval)
    if args.oracle_mode is not None:
        os.environ["ORACLE_MODE"] = str(args.oracle_mode)
    if args.no_llm:
        os.environ["ORACLE_LLM"] = "false"
        os.environ["UNDERTAKER_LLM"] = "false"
        os.environ["VULTURE_LLM"] = "false"
        os.environ["GENERAL_LLM"] = "false"

    oracle_int = int(os.getenv("ORACLE_INTERVAL", "10"))
    undertaker_int = int(os.getenv("UNDERTAKER_INTERVAL", "15"))
    vulture_int = int(os.getenv("VULTURE_INTERVAL", "15"))
    general_int = int(os.getenv("GENERAL_INTERVAL", "15"))
    o_mode = os.getenv("ORACLE_MODE", "mock")

    if args.mode == "api":
        print(
            f"[CASCADE] Starting CASCADE Streaming API & Web Dashboard on http://{args.host}:{args.port}\n"
            f"          Oracle: {oracle_int}s ({o_mode}) | Undertaker: {undertaker_int}s | Vulture: {vulture_int}s | General: {general_int}s"
        )
        uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=False)
    else:
        from app.src.agents.swarm import main as run_swarm_cli
        sys.argv = [sys.argv[0]]
        if args.oracle_mode:
            sys.argv.extend(["--oracle-mode", args.oracle_mode])
        if args.interval is not None:
            sys.argv.extend(["--oracle-interval", str(args.interval)])
        if args.undertaker_interval is not None:
            sys.argv.extend(["--undertaker-interval", str(args.undertaker_interval)])
        if args.vulture_interval is not None:
            sys.argv.extend(["--vulture-interval", str(args.vulture_interval)])
        if args.general_interval is not None:
            sys.argv.extend(["--general-interval", str(args.general_interval)])
        if args.no_llm:
            sys.argv.extend(["--no-oracle-llm", "--no-undertaker-llm", "--no-vulture-llm", "--no-general-llm"])
        run_swarm_cli()


if __name__ == "__main__":
    main()
