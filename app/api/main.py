#!/usr/bin/env python3
"""
main.py — FastAPI Application Entrypoint for CASCADE Multi-Agent Swarm.

Provides HTTP REST endpoints, Server-Sent Events (SSE) streaming,
full-duplex WebSockets, and hosts the built-in real-time dashboard.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from dotenv import load_dotenv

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

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Add project root to sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(_PROJECT_ROOT))

load_dotenv()

from app.api.routes.agents import router as agents_router
from app.api.routes.blackboard import router as blackboard_router
from app.api.routes.chat import router as chat_router
from app.api.routes.stream import router as stream_router
from app.api.routes.swarm import router as swarm_router
from app.api.routes.verdicts import router as verdicts_router
from app.api.routes.websockets import router as websockets_router
from app.api.stream_manager import stream_manager

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] [%(levelname)s] %(message)s",
)
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for automated startup and graceful shutdown."""
    logger.info("=================================================================")
    logger.info("  🚀 CASCADE Multi-Agent Streaming API & Web Server Starting     ")
    logger.info("  📡 SSE Endpoints:        /api/stream/{blackboard,agent,verdicts}")
    logger.info("  💬 Full-Duplex Chat WS:  /ws/chat                              ")
    logger.info("  📊 Real-time Dashboard:  http://localhost:8000/                ")
    logger.info("  📖 OpenAPI Swagger Docs: http://localhost:8000/docs            ")
    logger.info("=================================================================")

    # Optionally auto-start swarm if AUTO_START_SWARM env var is true
    if os.getenv("AUTO_START_SWARM", "true").lower() in ("true", "1", "yes"):
        logger.info("Auto-starting background multi-agent swarm orchestrator...")
        await stream_manager.start_swarm()

    yield

    logger.info("Shutting down CASCADE API server and stopping swarm...")
    await stream_manager.stop_swarm()
    logger.info("CASCADE API shutdown complete.")


app = FastAPI(
    title="CASCADE Financial Multi-Agent Swarm API",
    description=(
        "Production-grade Streaming API & Full-Duplex Chat Interface for the CASCADE "
        "Autonomous Multi-Agent Financial Risk & Liquidation Swarm."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(stream_router)
app.include_router(websockets_router)
app.include_router(chat_router)
app.include_router(blackboard_router)
app.include_router(agents_router)
app.include_router(verdicts_router)
app.include_router(swarm_router)

# Mount Static Files for Dashboard
_STATIC_DIR = Path(__file__).resolve().parent / "static"
if not _STATIC_DIR.exists():
    _STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serves the real-time interactive cyber-finance dashboard."""
    index_file = _STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(
        content={
            "status": "online",
            "message": "CASCADE Swarm API is running. Access /docs for OpenAPI specifications.",
        }
    )


@app.get("/app.js", include_in_schema=False)
async def serve_app_js():
    js_file = _STATIC_DIR / "app.js"
    if js_file.exists():
        return FileResponse(str(js_file), media_type="application/javascript")
    return JSONResponse(status_code=404, content={"detail": "app.js not found"})


@app.get("/style.css", include_in_schema=False)
async def serve_style_css():
    css_file = _STATIC_DIR / "style.css"
    if css_file.exists():
        return FileResponse(str(css_file), media_type="text/css")
    return JSONResponse(status_code=404, content={"detail": "style.css not found"})



@app.get("/api/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "CASCADE Swarm API",
        "swarm_running": stream_manager.is_running,
        "active_agents": [k for k, v in stream_manager.agents.items() if not v.shutdown] if stream_manager.is_running else [],
    }


def main():
    """CLI launcher using uvicorn with support for tick fetch period and swarm configuration args."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="CASCADE Multi-Agent Swarm API Server")
    parser.add_argument(
        "--tick-interval",
        "--tick-fetch-period",
        "--interval",
        "-i",
        dest="tick_interval",
        type=int,
        default=None,
        help="Global tick fetch period / Oracle tick interval in seconds (default: from ORACLE_INTERVAL or 10)",
    )
    parser.add_argument(
        "--oracle-interval",
        type=int,
        default=None,
        help="Oracle tick fetch period in seconds",
    )
    
    parser.add_argument(
        "--oracle-mode",
        choices=["live", "mock"],
        default="mock",
        help="Oracle data mode: 'live' (KuCoin) or 'mock'",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("HOST", "0.0.0.0"),
        help="Bind host for FastAPI server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Bind port for FastAPI server (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload",
    )

    args = parser.parse_args()

    # Propagate CLI arguments to environment variables for swarm startup
    if args.tick_interval is not None:
        os.environ["ORACLE_INTERVAL"] = str(args.tick_interval)
    if args.oracle_interval is not None:
        os.environ["ORACLE_INTERVAL"] = str(args.oracle_interval)
    if args.oracle_mode is not None:
        os.environ["ORACLE_MODE"] = str(args.oracle_mode)

    oracle_int = int(os.getenv("ORACLE_INTERVAL", "10"))
    o_mode = os.getenv("ORACLE_MODE", "mock")

    logger.info(
        f"Starting CASCADE API (Oracle Data Fetch Tick: {oracle_int}s [{o_mode}] | "
        f"Undertaker, Vulture & General: Event-Driven Reaction)"
    )

    uvicorn.run("app.api.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()

