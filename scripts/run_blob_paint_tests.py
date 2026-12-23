"""Blob-painter generation tests driven through the real MCP server (stdio).

No photo goes in: each test is an LLM-written 2D canvas program (instructions) -> target raster
-> gradient-descent Gaussian blob painting from noise (sparse Adam, coarse-to-fine, crops,
error-driven densification).  The MCP tool `generate_blobs` returns JSON + blob painting PNG +
filmstrip PNG + target PNG.

Outputs: outputs/blob_tests/<name>/{01_target.png, 02_blob_painting.png, 03_filmstrip.png, report.json}
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "blob_tests"

TESTS = [
    {"name": "apple", "program": ROOT / "examples" / "canvas_programs" / "apple_2d.py",
     "steps": 240, "n_initial": 300, "n_max": 3000, "seed": 7},
    {"name": "sunset", "program": ROOT / "examples" / "canvas_programs" / "sunset_mountains.py",
     "steps": 220, "n_initial": 300, "n_max": 2800, "seed": 11},
    {"name": "face", "program": ROOT / "examples" / "canvas_programs" / "portrait_face.py",
     "steps": 240, "n_initial": 300, "n_max": 3200, "seed": 7},
]


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


async def main(only: str | None, steps_scale: float) -> int:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(OUT_ROOT / "engine_state")
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    summary = []
    async with Client(params) as client:
        tools = await client.list_tools()
        names = sorted(t.name for t in tools.tools)
        print("MCP tools:", len(names), "| has generate_blobs:", "generate_blobs" in names)
        ref = json.loads(_texts(await client.call_tool("get_canvas_reference", {}))[0])
        print("canvas reference layers:", sorted(ref["layers"].keys()))
        for spec in TESTS:
            if only and spec["name"] != only:
                continue
            out_dir = OUT_ROOT / spec["name"]
            out_dir.mkdir(parents=True, exist_ok=True)
            code = spec["program"].read_text(encoding="utf-8")
            steps = max(20, int(spec["steps"] * steps_scale))
            t = time.time()
            res = await client.call_tool("generate_blobs", {
                "code": code, "steps": steps, "n_initial": spec["n_initial"], "n_max": spec["n_max"],
                "seed": spec["seed"], "name": spec["name"]})
            imgs = _images(res)
            payload = json.loads(_texts(res)[0])
            if payload.get("status") != "painted":
                print("FAILED", spec["name"], payload)
                summary.append({"name": spec["name"], "error": payload})
                continue
            # image order from generate_blobs: painting, filmstrip, target
            names_out = ["02_blob_painting.png", "03_filmstrip.png", "01_target.png"]
            for img, fn in zip(imgs, names_out):
                (out_dir / fn).write_bytes(base64.b64decode(img.data))
            report = {"name": spec["name"], "program": str(spec["program"].relative_to(ROOT)), "seconds": round(time.time() - t, 2),
                      "steps": steps, "n_initial": spec["n_initial"], "n_max": spec["n_max"], "seed": spec["seed"],
                      "painting_id": payload.get("painting_id"), "target_id": payload.get("target_id"),
                      "metrics": payload.get("metrics"), "target_diagnostics": payload.get("target_diagnostics"),
                      "images_attached": len(imgs), "history": payload.get("history")}
            (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
            m = payload["metrics"]
            print(f"[{spec['name']}] {time.time() - t:.1f}s | blobs {m.get('n_splats')} | steps {m.get('steps_completed')}/{steps} "
                  f"| PSNR {m.get('psnr')} | SSIM {m.get('ssim')} | loss {m.get('loss_first')}->{m.get('loss_last')} | images {len(imgs)}")
            summary.append({k: report[k] for k in ("name", "seconds", "steps", "metrics", "images_attached")})
    (OUT_ROOT / "summary.json").write_text(json.dumps({"tests": summary}, indent=1), encoding="utf-8")
    ok = all("error" not in r for r in summary) and len(summary) > 0
    print("BLOB TESTS OK" if ok else "BLOB TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--steps-scale", type=float, default=1.0)
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.only, args.steps_scale)))
