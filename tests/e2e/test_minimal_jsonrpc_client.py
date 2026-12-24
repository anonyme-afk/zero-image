"""Second independent MCP client: raw JSON-RPC 2.0 over stdio (no MCP SDK)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_minimal_jsonrpc_client_can_drive_the_server():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "minimal_mcp_client.py")],
                          capture_output=True, text=True, encoding="utf-8", timeout=120, env=env, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "minimal JSON-RPC client acceptance: OK" in proc.stdout
    assert "tools/list -> 42 tools" in proc.stdout
