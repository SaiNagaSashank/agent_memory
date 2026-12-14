"""One-command launcher starting MLflow 3 UI (:5000) and Agent Memory Studio (:8000)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_memory.config import DEFAULT_DATA_DIR, load_env_settings  # noqa: E402


def main() -> int:
    os.environ["MEM0_TELEMETRY"] = "False"
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    env = load_env_settings()
    tracking_uri = env["mlflow_tracking_uri"]

    python_exe = sys.executable
    mlflow_cmd = [
        python_exe,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        tracking_uri,
        "--host",
        "127.0.0.1",
        "--port",
        "5000",
    ]
    studio_cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "app.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{ROOT_DIR}"

    print("Starting MLflow 3 Tracking Server on http://127.0.0.1:5000 ...")
    mlflow_proc = subprocess.Popen(mlflow_cmd, cwd=str(ROOT_DIR), env=child_env)
    time.sleep(2.0)

    print("Starting Agent Memory Studio on http://127.0.0.1:8000 ...")
    studio_proc = subprocess.Popen(studio_cmd, cwd=str(ROOT_DIR), env=child_env)

    print("\nDashboards ready:")
    print("  • Interactive Agent Memory Studio: http://127.0.0.1:8000")
    print("  • MLflow 3 GenAI Traces & Metrics: http://127.0.0.1:5000")
    print("Press Ctrl+C to stop both servers.\n")

    def _shutdown(*_args) -> None:
        for proc in (studio_proc, mlflow_proc):
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            if mlflow_proc.poll() is not None or studio_proc.poll() is not None:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()

    for proc in (studio_proc, mlflow_proc):
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
