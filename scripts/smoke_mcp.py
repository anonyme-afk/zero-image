"""Live MCP smoke test (official MCP Python client over stdio) for the visual construction engine.

Usage:  python scripts/smoke_mcp.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]

SCENE = {
    "name": "smoke",
    "camera": {"position": [0, 1.6, -4.5], "target": [0, 0.5, 0], "fov": 45},
    "environment": {"sky": {"zenith": [0.1, 0.25, 0.6], "horizon": [0.85, 0.55, 0.35]}, "ambient": 0.4},
    "lights": [{"type": "directional", "direction": [0.5, -0.45, 0.6], "color": [1.0, 0.72, 0.45], "intensity": 3.0}],
    "materials": {"ground": {"albedo": [0.35, 0.42, 0.25], "roughness": 0.9, "texture": "terrain"},
                  "red": {"albedo": [0.7, 0.15, 0.1], "roughness": 0.45, "texture": "wood"}},
    "objects": [
        {"id": "ground", "type": "plane", "params": {"width": 20, "depth": 20}, "material": "ground"},
        {"id": "ball", "type": "sphere", "params": {"radius": 0.8, "segments": 20, "rings": 12},
         "position": [0, 0.8, 0], "material": "red"},
    ],
    "render": {"width": 320, "height": 180},
}


async def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(ROOT / "_preview" / "mcp_smoke")
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    async with Client(params) as client:
        tools = await client.list_tools()
        print("TOOLS:", sorted(t.name for t in tools.tools))
        st = json.loads((await client.call_tool("get_engine_status", {})).content[0].text)
        print("ENGINE:", st["engine"], "| version", st["version"], "| available", st["available"])
        built = json.loads((await client.call_tool("build_scene", {"scene": SCENE})).content[0].text)
        print("BUILD:", built["status"], built["scene_id"])
        res = await client.call_tool("render_scene", {"scene_id": built["scene_id"], "quality": "draft"})
        kinds = [getattr(c, "type", None) for c in res.content]
        print("RENDER content types:", kinds)
        payload = json.loads(res.content[0].text)
        print("RENDER:", payload["render_id"], payload["width"], "x", payload["height"],
              "| lum", payload["diagnostics"]["mean_luminance"], "| warnings", payload["diagnostics"]["warnings"])
        for c in res.content:
            if getattr(c, "type", None) == "image":
                print("IMAGE block:", c.mime_type, "b64 len", len(c.data))


if __name__ == "__main__":
    asyncio.run(main())
