import sys
import subprocess
import os

def run_mock_api():
    """Runs the mock market data API"""
    subprocess.run([sys.executable, "-m", "db.mock_oracle_data_api"])

def run_oracle():
    """Runs the Oracle agent in mock mode"""
    subprocess.run([sys.executable, "-m", "app.src.agents.oracle", "--mode", "mock"])

def run_undertaker():
    """Runs the Undertaker agent with the real database"""
    subprocess.run([sys.executable, "-m", "app.src.agents.undertaker"])

def run_undertaker_mock_db():
    """Runs the Undertaker agent with mock DB loans"""
    env = os.environ.copy()
    env["DATABASE_URL"] = "" # Override for fallback
    subprocess.run([sys.executable, "-m", "app.src.agents.undertaker"], env=env)

def run_vulture():
    """Runs the Vulture agent with real database"""
    subprocess.run([sys.executable, "-m", "app.src.agents.vulture"])

def run_api():
    """Runs the FastAPI streaming API & web dashboard server"""
    subprocess.run([sys.executable, "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"])


