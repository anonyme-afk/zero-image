"""Retrieval-guided synthesis test — wooden fishing boat at sunset, driven through the real MCP server.

The LLM (here: this script, acting on references the LLM found with its own search) supplies CC-licensed
reference photographs with provenance via add_reference; ZERO-IMAGE analyses them, builds a layered
composition, fuses it into a raster target (masks, transforms, Poisson/multiband blending, colour
harmonisation, procedural haze/glow/reflection), evaluates it, then the gradient-descent Gaussian blob
painter learns the target (fast + balanced presets).

Outputs: outputs/reference_tests/boat/{01_target.png, 02_blob_fast.png, 03_blob_balanced.png,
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
OUT = ROOT / "outputs" / "reference_tests" / "boat"

# References found by the LLM with its own search (Openverse/Flickr, CC BY 2.0) + provenance.
REFERENCES = [
    {"role": "subject", "url": "https://live.staticflickr.com/7581/16140939278_40174e3cca_b.jpg",
     "title": "Fishing Boat - 'Sea Quest'", "author": "Dave Hamster", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/14265068@N00/16140939278", "query": "fishing boat sea"},
    {"role": "ocean", "url": "https://live.staticflickr.com/8716/16941494116_fb52a1943e_b.jpg",
     "title": "casablanca-Ocean waves and fishing boys", "author": "ustung", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/126397594@N03/16941494116", "query": "ocean waves"},
    {"role": "sky", "url": "https://live.staticflickr.com/3879/15182745621_2af6b9f5b7_b.jpg",
     "title": "Sunset, sky clouds.", "author": "wwward0", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/15802578@N00/15182745621", "query": "sunset sky clouds"},
    {"role": "texture", "url": "https://live.staticflickr.com/6064/6028076059_16bde0a230_b.jpg",
     "title": "Wood Planks texture", "author": "Mary Vican", "source": "openverse:flickr",
     "license": "by 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/",
     "landing_url": "https://www.flickr.com/photos/26499572@N08/6028076059", "query": "wood planks texture"},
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
    report: dict = {"experiment": "retrieval_guided_boat", "references": [], "steps": {}}
    async with Client(params) as client:
        # 1. register references supplied by the LLM (URL + provenance)
        refs = {}
        for r in REFERENCES:
            res = json.loads(_texts(await client.call_tool("add_reference", r))[0])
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

        # 3. layered composition (LLM's visual plan)
        comp = {
            "name": "wooden fishing boat at sunset (reference synthesis)",
            "width": 384, "height": 216,
            "background": {"type": "linear", "p0": [0.5, 0.0], "p1": [0.5, 1.0], "colors": [[0.07, 0.10, 0.28], [0.95, 0.45, 0.20]]},
            "layers": [
                {"id": "sky", "asset_id": refs["sky"]["ref_id"], "role": "sky", "mask": "none",
                 "position": [0.50, 0.40], "scale": 1.06, "z": 0, "adjust": {"exposure": -0.05, "saturation": 1.05}},
                {"id": "ocean", "asset_id": refs["ocean"]["ref_id"], "role": "ocean", "mask": "none",
                 "crop": [0.0, 0.38, 1.0, 1.0], "position": [0.50, 0.93], "scale": 1.06, "z": 1,
                 "blend": "multiband", "feather": 0.012, "adjust": {"exposure": -0.25, "contrast": 1.05, "saturation": 0.95, "temperature": 0.10}},
                {"id": "boat", "asset_id": refs["subject"]["ref_id"], "role": "subject", "mask": "auto",
                 "crop": [0.05, 0.30, 0.66, 0.97], "position": [0.45, 0.615], "scale": 0.30, "z": 2,
                 "blend": "normal", "feather": 0.004, "adjust": {"exposure": -0.10, "contrast": 1.06, "saturation": 0.92, "temperature": 0.12}},
                {"id": "pier", "asset_id": refs["texture"]["ref_id"], "role": "texture", "mask": "none",
                 "crop": [0.0, 0.15, 0.75, 0.72], "position": [0.07, 1.02], "scale": 0.36, "rotation": -7.0, "z": 3,
                 "blend": "normal", "feather": 0.006, "opacity": 0.96, "adjust": {"exposure": -0.55, "contrast": 1.05, "saturation": 0.8, "temperature": 0.10}},
            ],
            "procedural": [
                {"type": "haze", "color": [1.0, 0.62, 0.36], "strength": 0.20, "top": 0.34, "bottom": 0.62},
                {"type": "glow", "center": [0.60, 0.555], "radii": [0.30, 0.22], "color": [1.0, 0.66, 0.36], "strength": 0.22},
                {"type": "reflection", "layer": "boat", "horizon_y": 0.565, "center_x": 0.45, "opacity": 0.38, "stretch": 0.72, "blur": 2.0},
                {"type": "vignette", "amount": 0.26, "inner": 0.50, "outer": 1.08},
                {"type": "grain", "amount": 0.010, "seed": 3},
                {"type": "grade", "contrast": 1.05, "saturation": 1.08, "temperature": 0.06},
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
