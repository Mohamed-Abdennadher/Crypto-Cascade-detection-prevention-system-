#!/usr/bin/env python3
"""
swarm.py — CASCADE multi-agent orchestrator.

Runs all agents in a SINGLE process so they share the same
in-memory Blackboard `bus` singleton. This connects Oracle,
Undertaker, and Vulture Population seamlessly across threads.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import os
from pathlib import Path

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

load_dotenv()

import constants

logger = logging.getLogger("swarm")
logger.setLevel(logging.INFO)

# Console handler for swarm orchestrator
_ch = logging.StreamHandler()
_ch.setLevel(logging.INFO)
_ch.setFormatter(logging.Formatter("%(asctime)s [%(name)s] [%(levelname)s] %(message)s"))
logger.addHandler(_ch)


def reset_log_files():
    """Truncate all log files in logs/ directory on fresh swarm run."""
    logs_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs"
    if logs_dir.exists():
        for log_file in logs_dir.glob("*.log"):
            try:
                with open(log_file, "w", encoding="utf-8") as f:
                    f.truncate(0)
            except Exception as e:
                logger.debug(f"Could not truncate {log_file.name}: {e}")


async def run_swarm(
    oracle_mode: str = "mock",
    oracle_interval: int = 5,
    undertaker_interval: int = constants.TICK_SECONDS,
    vulture_interval: int = constants.TICK_SECONDS,
    general_interval: int = 10,
    oracle_llm: bool = True,
    undertaker_llm: bool = True,
    vulture_llm: bool = True,
    general_llm: bool = True,
    oracle_model: str = None,
    oracle_api_key: str = None,
    oracle_base_url: str = None,
    undertaker_model: str = None,
    undertaker_api_key: str = None,
    undertaker_base_url: str = None,
    vulture_model: str = None,
    vulture_api_key: str = None,
    vulture_base_url: str = None,
    general_model: str = None,
    general_api_key: str = None,
    general_base_url: str = None,
):
    """Launch Oracle + Undertaker + Vulture + General concurrently in the same event loop (shared bus)."""
    # Reset log files on fresh run
    reset_log_files()

    # Import AFTER dotenv so env vars are available
    from app.src.agents.general import GeneralAgent
    from app.src.agents.oracle import OracleAgent
    from app.src.agents.undertaker import UndertakerAgent
    from app.src.agents.vulture import VultureAgent

    # API keys configuration per agent
    def _clean_env(value):
        return value.strip() if isinstance(value, str) else value

    resolved_oracle_api_key = _clean_env(oracle_api_key or os.getenv("NVIDEA_API_KEY", os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY"))))
    resolved_undertaker_api_key = _clean_env(undertaker_api_key or os.getenv("NVIDEA_API_KEY2", os.getenv("UNDERTAKER_LLM_API_KEY", os.getenv("LLM_API_KEY"))))
    resolved_vulture_api_key = _clean_env(
        vulture_api_key
        or os.getenv("NVIDEA_API_KEY3")
        or os.getenv("VULTURE_LLM_API_KEY")
        or os.getenv("KEY_3SPARE")
        or os.getenv("UNDERTAKER_LLM_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    resolved_general_api_key = _clean_env(general_api_key or os.getenv("NVIDEA_API_KEY4", os.getenv("GENERAL_LLM_API_KEY", os.getenv("LLM_API_KEY"))))

    oracle = OracleAgent(
        mode=oracle_mode,
        tick_seconds=oracle_interval,
        llm_enabled=oracle_llm,
        model=oracle_model,
        api_key=resolved_oracle_api_key,
        base_url=oracle_base_url,
    )
    undertaker = UndertakerAgent(
        tick_seconds=undertaker_interval,
        llm_enabled=undertaker_llm,
        model=undertaker_model,
        api_key=resolved_undertaker_api_key,
        base_url=undertaker_base_url,
    )
    vulture = VultureAgent(
        tick_seconds=vulture_interval,
        llm_enabled=vulture_llm,
        model=vulture_model,
        api_key=resolved_vulture_api_key,
        base_url=vulture_base_url,
    )
    general = GeneralAgent(
        tick_seconds=general_interval,
        llm_enabled=general_llm,
        model=general_model,
        api_key=resolved_general_api_key,
        base_url=general_base_url,
    )

    logger.info(
        f"╔════════════════════════════════════════════════════════════════════╗\n"
        f"                   CASCADE Swarm Orchestrator Active                  \n"
        f"    Oracle:     mode={oracle_mode}, tick={oracle_interval}s, LLM={'ON' if oracle_llm else 'OFF'}"
        + (f", model={oracle._llm_model}" if oracle._llm_model else "") + "\n"
        f"    Undertaker: tick={undertaker_interval}s, LLM={'ON' if undertaker_llm else 'OFF'}"
        + (f", model={undertaker._llm_model}" if undertaker._llm_model else "") + "\n"
        f"    Vulture:    tick={vulture_interval}s, LLM={'ON' if vulture_llm else 'OFF'}"
        + (f", model={vulture._llm_model}" if vulture._llm_model else "") + "\n"
        f"    General:    tick={general_interval}s, LLM={'ON' if general_llm else 'OFF'}"
        + (f", model={general._llm_model}" if general._llm_model else "") +
        f"\n╚════════════════════════════════════════════════════════════════════╝"
    )

    await asyncio.gather(
        oracle.run(),
        undertaker.run(),
        vulture.run(),
        general.run(),
    )


def main():
    parser = argparse.ArgumentParser(description="CASCADE Swarm — multi-agent orchestrator")
    parser.add_argument("--oracle-mode", choices=["live", "mock"], default="mock")
    parser.add_argument("--oracle-interval", type=int, default=5)
    parser.add_argument("--undertaker-interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--vulture-interval", type=int, default=constants.TICK_SECONDS)
    parser.add_argument("--general-interval", type=int, default=10)
    parser.add_argument("--no-oracle-llm", action="store_true")
    parser.add_argument("--no-undertaker-llm", action="store_true")
    parser.add_argument("--no-vulture-llm", action="store_true")
    parser.add_argument("--no-general-llm", action="store_true")

    parser.add_argument("--oracle-model", type=str, default=None, help="Override LLM model for Oracle")
    parser.add_argument("--oracle-api-key", type=str, default=None, help="Override API key for Oracle LLM")
    parser.add_argument("--oracle-base-url", type=str, default=None, help="Override base URL for Oracle LLM")

    parser.add_argument("--undertaker-model", type=str, default=None, help="Override LLM model for Undertaker")
    parser.add_argument("--undertaker-api-key", type=str, default=None, help="Override API key for Undertaker LLM")
    parser.add_argument("--undertaker-base-url", type=str, default=None, help="Override base URL for Undertaker LLM")

    parser.add_argument("--vulture-model", type=str, default=None, help="Override LLM model for Vulture")
    parser.add_argument("--vulture-api-key", type=str, default=None, help="Override API key for Vulture LLM")
    parser.add_argument("--vulture-base-url", type=str, default=None, help="Override base URL for Vulture LLM")

    parser.add_argument("--general-model", type=str, default=None, help="Override LLM model for General")
    parser.add_argument("--general-api-key", type=str, default=None, help="Override API key for General LLM")
    parser.add_argument("--general-base-url", type=str, default=None, help="Override base URL for General LLM")

    args = parser.parse_args()

    asyncio.run(
        run_swarm(
            oracle_mode=args.oracle_mode,
            oracle_interval=args.oracle_interval,
            undertaker_interval=args.undertaker_interval,
            vulture_interval=args.vulture_interval,
            general_interval=args.general_interval,
            oracle_llm=not args.no_oracle_llm,
            undertaker_llm=not args.no_undertaker_llm,
            vulture_llm=not args.no_vulture_llm,
            general_llm=not args.no_general_llm,
            oracle_model=args.oracle_model,
            oracle_api_key=args.oracle_api_key,
            oracle_base_url=args.oracle_base_url,
            undertaker_model=args.undertaker_model,
            undertaker_api_key=args.undertaker_api_key,
            undertaker_base_url=args.undertaker_base_url,
            vulture_model=args.vulture_model,
            vulture_api_key=args.vulture_api_key,
            vulture_base_url=args.vulture_base_url,
            general_model=args.general_model,
            general_api_key=args.general_api_key,
            general_base_url=args.general_base_url,
        )
    )


if __name__ == "__main__":
    main()
