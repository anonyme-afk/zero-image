"""Retrieval-guided synthesis test — a dolphin in a living room, driven through the real MCP server.

The LLM (here: this script, acting on references the LLM found with its own search) supplies CC-licensed
reference photographs with provenance via add_reference (base64 bytes + original URL for provenance); ZERO-IMAGE
analyses them, builds a layered composition, fuses it into a raster target (GrabCut mask, flip, colour
harmonisation, procedural shadow/reflection/vignette/grain), evaluates it, then the gradient-descent Gaussian
blob painter learns the target (fast + balanced presets).

Outputs: outputs/reference_tests/dolphin_house/{01_target.png, 02_blob_fast.png, 03_blob_balanced.png,
filmstrips, report.json}
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reference_tests" / "dolphin_house"
CACHE = ROOT / "_preview" / "cand" / "references"

# References found by the LLM with its own search (Flickr, CC BY 2.0 / public domain mark) + provenance.
REFERENCES = [
    {"role": "subject", "file": "ref_833c32553b.jpg", "url": "https://live.staticflickr.com/34/98391847_4260937c65_b.jpg",
     "title": "Dolphin Encounter", "author": "Just Taken Pics", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/63797645@N00/98391847", "query": "dolphin"},
    {"role": "interior", "file": "ref_ec1084c949.jpg", "url": "https://live.staticflickr.com/3797/10798143964_5fc2e95a00_b.jpg",
     "title": "Modern living room interior | Design Loft", "author": "Foto Miki Digital", "source": "openverse:flickr",
     "license": "pdm 1.0", "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
     "landing_url": "https://www.flickr.com/photos/96511847@N04/10798143964", "query": "modern living room interior"},
]


def _texts(res):
    return [c.text for c in res.content if getattr(c, "type", None) == "text"]


def _images(res):
    return [c for c in res.content if getattr(c, "type", None) == "image"]


def _save(img, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(img.data))


async def main() -> int:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["ZERO_IMAGE_OUTPUT_DIR"] = str(OUT / "engine_state")
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "zero_image_mcp" / "server" / "zero_image_mcp.py")],
                                   env=env, cwd=str(ROOT))
    report: dict = {"experiment": "retrieval_guided_dolphin_in_house", "references": [], "steps": {}}
    async with Client(params) as client:
        # 1. register references supplied by the LLM (base64 bytes + original URL + provenance)
        refs = {}
        for r in REFERENCES:
            b64 = base64.b64encode((CACHE / r["file"]).read_bytes()).decode("ascii")
            args = {k: v for k, v in r.items() if k != "file"}
            args["data_base64"] = b64
            res = json.loads(_texts(await client.call_tool("add_reference", args))[0])
            refs[r["role"]] = res
            report["references"].append({k: res.get(k) for k in ("ref_id", "role", "title", "author", "source",
                                                                  "license", "license_url", "landing_url", "url",
                                                                  "width", "height", "sha256", "downloaded_at")})
            print(f"[ref] {r['role']:8s} {res['ref_id']} {res['width']}x{res['height']} | {res['title'][:40]} | {res['author'][:24]} | {res['license']}")

        # 2. analyse references
        analyses = {}
        for role, rec in refs.items():
            t = time.time()
            a = json.loads(_texts(await client.call_tool("analyze_reference", {"ref_id": rec["ref_id"]}))[0])
            analyses[role] = a["analysis"]
            print(f"[analyze] {role:8s} {time.time() - t:.2f}s mask={a['analysis']['mask']['method']} cov={a['analysis']['mask']['coverage']} horizon={a['analysis']['horizon']['y']}")

        # 3. layered composition (LLM's visual plan: dolphin standing on the floor of a modern living room)
        comp = {
            "name": "dolphin in a living room (reference synthesis)",
            "width": 384, "height": 288,
            "background": {"type": "solid", "color": [0.10, 0.09, 0.08]},
            "layers": [
                {"id": "room", "asset_id": refs["interior"]["ref_id"], "role": "interior", "mask": "none",
                 "position": [0.50, 0.50], "scale": 1.0, "z": 0,
                 "adjust": {"exposure": -0.06, "contrast": 1.02, "saturation": 0.95}},
                {"id": "dolphin", "asset_id": refs["subject"]["ref_id"], "role": "subject", "mask": "auto",
                 "crop": [0.06, 0.24, 0.97, 1.0], "flip_x": True, "position": [0.48, 0.68], "scale": 0.72, "z": 2,
                 "feather": 0.004,
                 "adjust": {"exposure": -0.08, "contrast": 1.06, "saturation": 0.92, "temperature": 0.18}},
            ],
            "procedural": [
                {"type": "shadow", "center": [0.48, 0.935], "radii": [0.26, 0.055], "strength": 0.45},
                {"type": "reflection", "layer": "dolphin", "horizon_y": 0.94, "center_x": 0.48, "opacity": 0.20,
                 "stretch": 0.42, "blur": 2.5, "tint": [0.88, 0.86, 0.80]},
                {"type": "vignette", "amount": 0.22, "inner": 0.48, "outer": 1.06},
                {"type": "grain", "amount": 0.008, "seed": 5},
                {"type": "grade", "contrast": 1.04, "saturation": 1.05, "temperature": 0.03},
            ],
        }
        t = time.time()
        created = json.loads(_texts(await client.call_tool("create_composition", {"composition": comp}))[0])
        cid = created["composition_id"]
        print(f"[compose] {cid} layers={created['layers']} procedural={created['procedural']}")
        rr = await client.call_tool("render_composition", {"composition_id": cid})
        target_json = json.loads(_texts(rr)[0]); timgs = _images(rr)
        _save(timgs[0], OUT / "01_target.png")
        report["steps"]["render_composition"] = {"seconds": round(time.time() - t, 2), "composition_id": cid,
                                                 "target_id": target_json["target_id"], "diagnostics": target_json["diagnostics"]}
        print(f"[render_composition] {time.time() - t:.2f}s -> {target_json['target_id']} | lum {target_json['diagnostics']['mean_luminance']} std {target_json['diagnostics']['std_luminance']} edge {target_json['diagnostics']['edge_density']} col {target_json['diagnostics']['colorfulness']}")
        for l in target_json["diagnostics"]["layers"]:
            print("   layer", l["id"], l["mask"], l["blend_used"], "cov", l["coverage"], "bbox", l["bbox"])

        # 4. stage-B evaluation
        ev = json.loads(_texts(await client.call_tool("evaluate_composition", {"target_id": target_json["target_id"]}))[0])
        report["steps"]["evaluate_composition"] = ev

        # 5. Gaussian blob painting (fast then balanced)
        paints = {}
        for quality, fname in (("fast", "02_blob_fast.png"), ("balanced", "03_blob_balanced.png")):
            t = time.time()
            pr = await client.call_tool("paint_blobs", {"source_id": target_json["target_id"], "quality": quality})
            pj = json.loads(_texts(pr)[0]); pimgs = _images(pr)
            _save(pimgs[0], OUT / fname)
            if len(pimgs) > 1:
                _save(pimgs[1], OUT / fname.replace(".png", "_filmstrip.png"))
            paints[quality] = {"seconds": round(time.time() - t, 2), "metrics": pj["metrics"], "painting_id": pj["painting_id"]}
            m = pj["metrics"]
            print(f"[paint_blobs:{quality}] {time.time() - t:.1f}s | blobs {m['n_splats']} steps {m['steps_completed']} | PSNR {m['psnr']} SSIM {m['ssim']} | {m['width']}x{m['height']}")
        report["steps"]["paint_blobs"] = paints

        # 6. separate A/B/C evaluation
        from zero_image.evaluation import evaluate_reference, evaluate_reconstruction
        A = [evaluate_reference(r, analyses.get(r["role"])) for r in report["references"]]
        report["evaluation"] = {
            "A_reference_quality": A,
            "B_composition_quality": ev["B_composition_quality"],
            "C_gaussian_reconstruction_quality": {q: evaluate_reconstruction(p["metrics"]) for q, p in paints.items()},
            "warning": "A, B and C are independent; high PSNR/SSIM only means the blobs reproduced the target.",
        }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", OUT / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
