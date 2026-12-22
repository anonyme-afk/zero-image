import asyncio
import json
import os
import sys
from pathlib import Path

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_TOOLS = {"generate_image", "edit_image", "upscale_image", "get_generation_status",
                  "cancel_generation", "list_generated_images", "get_engine_status"}


def _server_params(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(tmp_path / "out")
    env["ZERO_IMAGE_MODEL_DIR"] = str(tmp_path / "missing_models")
    return StdioServerParameters(command=sys.executable,
                                 args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                 env=env, cwd=str(ROOT))


def test_mcp_discovery_and_status(tmp_path):
    async def run():
        async with Client(_server_params(tmp_path)) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools.tools}
            assert REQUIRED_TOOLS <= names
            res = await client.call_tool("get_engine_status", {})
            text = "".join(getattr(c, "text", "") for c in res.content)
            st = json.loads(text)
            assert st["engine"].startswith("ZERO-IMAGE")
            assert "available" in st
            res2 = await client.call_tool("generate_image", {"prompt": "a castle", "wait": True})
            text2 = "".join(getattr(c, "text", "") for c in res2.content)
            payload = json.loads(text2)
            assert payload["status"] in ("failed", "queued", "running")
            if payload["status"] == "failed":
                assert "error" in payload
    asyncio.run(run())
