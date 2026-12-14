"""One-command launcher starting MLflow 3 UI (:5000) and Agent Memory Studio (:8000)."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agent_memory.config import DEFAULT_DATA_DIR, load_env_settings  # noqa: E402


def _kill_children_with_launcher() -> None:
    """On Windows, put this process in a job object that kills all children when it exits.

    Without this, closing the terminal or killing the launcher leaves MLflow/uvicorn
    running and the next start fails with "port already in use".
    """
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
        ]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return
    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # 9 = ExtendedLimitInformation
    kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    # Keep the handle open for the life of the process; children inherit job membership.
    globals()["_JOB_HANDLE"] = job


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _check_infra(env: dict[str, str]) -> list[str]:
    """Return a list of problems with the services configured in .env / .env.infra."""
    problems: list[str] = []
    if env["storage_backend"] == "s3":
        try:
            from agent_memory.storage import S3ObjectStore

            S3ObjectStore(
                bucket=env["s3_bucket"], prefix=env["s3_prefix"], region=env["s3_region"],
                endpoint_url=env["s3_endpoint_url"], access_key_id=env["s3_access_key_id"],
                secret_access_key=env["s3_secret_access_key"],
            ).list_objects()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"SeaweedFS/S3 at {env['s3_endpoint_url']}: {exc}")
    if env["vector_backend"] == "qdrant_server":
        try:
            import warnings

            from qdrant_client import QdrantClient

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                client = QdrantClient(url=env["qdrant_url"], api_key=env["qdrant_api_key"] or None, timeout=3)
                client.get_collections()
                client.close()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Qdrant at {env['qdrant_url']}: {exc}")
    if env["working_backend"] == "langgraph_postgres":
        try:
            import psycopg

            with psycopg.connect(env["postgres_url"], connect_timeout=3) as conn:
                conn.execute("SELECT 1")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Postgres (working memory): {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
    return problems


def main() -> int:
    os.environ["MEM0_TELEMETRY"] = "False"
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    env = load_env_settings()
    tracking_uri = env["mlflow_tracking_uri"]

    busy = [p for p in (5000, 8000) if not _port_free(p)]
    if busy:
        print(f"Port(s) {busy} already in use. Stop the other server first (an earlier start_dashboards run?).")
        print("  Find it with:  Get-NetTCPConnection -LocalPort " + ",".join(map(str, busy)) + " -State Listen")
        return 1
    problems = _check_infra(env)
    if problems:
        print("Infrastructure is not reachable:")
        for p in problems:
            print(f"  - {p}")
        print("Start Docker Desktop, then run:  python scripts/setup_infra.py")
        print("(Or roll back to local stores by setting STORAGE_BACKEND=local, VECTOR_BACKEND=qdrant_embedded,")
        print(" WORKING_BACKEND=sqlite in .env.infra.)")
        return 1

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

    _kill_children_with_launcher()
    print("Starting MLflow 3 Tracking Server on http://127.0.0.1:5000 ...")
    mlflow_proc = subprocess.Popen(mlflow_cmd, cwd=str(ROOT_DIR), env=child_env)
    time.sleep(2.0)

    print("Starting Agent Memory Studio on http://127.0.0.1:8000 ...")
    studio_proc = subprocess.Popen(studio_cmd, cwd=str(ROOT_DIR), env=child_env)

    # Wait until the Studio actually answers instead of announcing success blindly.
    import urllib.request

    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if studio_proc.poll() is not None:
            print(f"\nAgent Memory Studio exited with code {studio_proc.returncode}; see the error above.")
            mlflow_proc.terminate()
            return 1
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2)
            break
        except Exception:  # noqa: BLE001 - still starting
            time.sleep(1)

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
                name = "MLflow" if mlflow_proc.poll() is not None else "Agent Memory Studio"
                print(f"\n{name} stopped unexpectedly; shutting down the other server.")
                _shutdown()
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
