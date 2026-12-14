"""Pytest configuration ensuring clean isolated imports without workspace side effects."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["AGENT_MEMORY_SKIP_DEFAULT_APP"] = "1"
os.environ["MEM0_TELEMETRY"] = "False"
