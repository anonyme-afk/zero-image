"""A second, independent MCP client: raw JSON-RPC 2.0 over stdio, no MCP SDK.

Used as a multi-client acceptance check: the same ZERO-IMAGE MCP server is driven by the
official Python SDK client (tests/e2e, scripts/run_boat_acceptance.py) and by this minimal
hand-written client, proving the server speaks standard MCP and is not tied to one client library.

Usage:  python scripts/minimal_mcp_client.py
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MinimalMCPClient:
    def __init__(self, command: list[str], env: dict[str, str], cwd: str):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
                                     env=env, cwd=cwd)
        self._lines: queue.Queue[str] = queue.Queue()
        self._next_id = 0
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr: list[str] = []
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        for line in self.proc.stdout:
            line = line.strip()
            if line:
                self._lines.put(line)

    def _read_stderr(self) -> None:
        for line in self.proc.stderr:
            self._stderr.append(line.rstrip())

    def send(self, msg: dict) -> None:
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
        self._next_id += 1
        rid = self._next_id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._lines.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("id") == rid:
                if "error" in obj:
                    raise RuntimeError(f"MCP error for {method}: {obj['error']}")
                return obj["result"]
        raise TimeoutError(f"no response to {method} within {timeout}s; stderr={self._stderr[-5:]}")

    def notify(self, method: str) -> None:
        self.send({"jsonrpc": "2.0", "method": method})

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def main() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(ROOT / "_preview" / "minimal_client_out")
    client = MinimalMCPClient([sys.executable, str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")], env, str(ROOT))
    try:
        init = client.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                              "clientInfo": {"name": "minimal-jsonrpc-client", "version": "0.1"}})
        print("initialize ->", init["serverInfo"], "protocol", init.get("protocolVersion"))
        client.notify("notifications/initialized")

        tools = client.request("tools/list")
        names = sorted(t["name"] for t in tools["tools"])
        print("tools/list ->", len(names), "tools:", ", ".join(names[:6]), "...")

        st = client.request("tools/call", {"name": "get_engine_status", "arguments": {}})
        status = json.loads(st["content"][0]["text"])
        print("get_engine_status ->", status["engine"], "| available", status["available"])

        scene = {
            "name": "minimal client scene",
            "camera": {"position": [0, 1.6, -4.5], "target": [0, 0.5, 0], "fov": 45},
            "environment": {"sky": {"zenith": [0.1, 0.25, 0.6], "horizon": [0.85, 0.55, 0.35]}, "ambient": 0.4},
            "lights": [{"type": "directional", "direction": [0.5, -0.45, 0.6], "color": [1.0, 0.72, 0.45], "intensity": 3.0}],
            "materials": {"r": {"albedo": [0.7, 0.15, 0.1], "roughness": 0.45, "texture": "wood"},
                          "g": {"albedo": [0.35, 0.42, 0.25], "roughness": 0.9, "texture": "terrain"}},
            "objects": [{"id": "ground", "type": "plane", "params": {"width": 20, "depth": 20}, "material": "g"},
                        {"id": "ball", "type": "sphere", "params": {"radius": 0.8, "segments": 16, "rings": 10},
                         "position": [0, 0.8, 0], "material": "r"}],
            "render": {"width": 160, "height": 120},
        }
        built = client.request("tools/call", {"name": "build_scene", "arguments": {"scene": scene}})
        b = json.loads(built["content"][0]["text"])
        print("build_scene ->", b["status"], b["scene_id"])
        rendered = client.request("tools/call", {"name": "render_scene", "arguments": {"scene_id": b["scene_id"]}})
        kinds = [c["type"] for c in rendered["content"]]
        payload = json.loads(rendered["content"][0]["text"])
        img = next(c for c in rendered["content"] if c["type"] == "image")
        print("render_scene ->", payload["render_id"], payload["width"], "x", payload["height"], "| content:", kinds,
              "| image mime", img["mimeType"], "b64 len", len(img["data"]), "| lum", payload["diagnostics"]["mean_luminance"])
        assert kinds == ["text", "image"] and img["mimeType"] == "image/png" and len(img["data"]) > 500
        assert payload["diagnostics"]["objects"][0]["visible_pixels"] > 0
        print("minimal JSON-RPC client acceptance: OK")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
