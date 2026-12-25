"""A/B of the v0.6.2 realism layers: bump mapping, subsurface wrap, DOF, light bleed.

Each probe renders the same small field scene twice (feature off / on) and reports
measured statistics.  Run: PYTHONPATH=src python scripts/ab_photorealism_layers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from zero_image.visual.field2d import render_field  # noqa: E402


def _stats(img) -> dict:
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    g = a.mean(2)
    gy, gx = np.gradient(g)
    return {"mean": round(float(g.mean()), 4), "std": round(float(g.std()), 4),
            "grad": round(float(np.sqrt(gx * gx + gy * gy).mean()), 4),
            "p05": round(float(np.percentile(g, 5)), 4), "p95": round(float(np.percentile(g, 95)), 4)}


def _base(extra_mat: dict, post: dict | None = None, shapes: list | None = None) -> dict:
    mat = {"albedo": [0.70, 0.55, 0.40], "roughness": 0.45, "height": 0.05, "bevel": 0.9}
    mat.update(extra_mat)
    return {"name": "probe", "width": 160, "height": 160,
            "background": {"type": "linear", "colors": [[0.15, 0.17, 0.22], [0.35, 0.33, 0.30]],
                           "p0": [0.5, 0.0], "p1": [0.5, 1.0]},
            "materials": {"m": mat},
            "shapes": shapes or [{"type": "box", "cx": 0.5, "cy": 0.5, "w": 0.8, "h": 0.8, "round": 0.15, "material": "m"}],
            "lights": [{"type": "directional", "direction": [-0.5, -0.5, -0.70], "color": [1.0, 0.95, 0.88], "intensity": 2.6},
                       {"type": "ambient", "color": [0.6, 0.64, 0.75], "intensity": 0.65}],
            "post": post or {"grain": 0.0, "vignette": 0.0, "bloom": 0.0}, "render": {"aa": 1}}


def main() -> None:
    out = {}
    # 1. bump mapping on a wood-textured panel
    off, _ = render_field(_base({"tex": "wood", "tex_scale": 1.5, "tex_strength": 0.8, "bump": 0.0}), quality="draft")
    on, _ = render_field(_base({"tex": "wood", "tex_scale": 1.5, "tex_strength": 0.8, "bump": 2.5}), quality="draft")
    out["bump"] = {"off": _stats(off), "on": _stats(on)}
    off.save(ROOT / "outputs" / "ab_layers" / "bump_off.png"); on.save(ROOT / "outputs" / "ab_layers" / "bump_on.png")

    # 2. subsurface wrap on a skin-like sphere
    shapes = [{"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.34, "ry": 0.34, "material": "m"}]
    off, _ = render_field(_base({"albedo": [0.80, 0.60, 0.48], "roughness": 0.5, "sss": 0.0}, shapes=shapes), quality="draft")
    on, _ = render_field(_base({"albedo": [0.80, 0.60, 0.48], "roughness": 0.5, "sss": 0.7}, shapes=shapes), quality="draft")
    out["sss"] = {"off": _stats(off), "on": _stats(on)}
    off.save(ROOT / "outputs" / "ab_layers" / "sss_off.png"); on.save(ROOT / "outputs" / "ab_layers" / "sss_on.png")

    # 3. DOF: foreground box + far background gradient, camera focus on the box (depth 0)
    def dof_scene(dof: float) -> dict:
        sc = _base({}, post={"grain": 0.0, "vignette": 0.0, "bloom": 0.0,
                             "camera": {"dof": dof, "focus": 0.15, "bleed": 0.0, "fill": 0.0,
                                        "micro_contrast": 0.0, "chromatic_aberration": 0.0, "flare": 0.0,
                                        "vignette": 0.0, "grain": 0.0}})
        sc["materials"]["bg"] = {"albedo": [0.8, 0.8, 0.8], "roughness": 0.9, "height": 0.0, "bevel": 0.5,
                                 "tex": "stone", "tex_scale": 6.0, "tex_strength": 0.9}
        sc["shapes"] = [{"type": "plane", "cx": 0.5, "cy": 0.5, "w": 1.02, "h": 1.02, "material": "bg", "z": 0},
                        {"type": "box", "cx": 0.5, "cy": 0.5, "w": 0.35, "h": 0.35, "round": 0.2, "material": "m", "z": 10}]
        return sc

    off, _ = render_field(dof_scene(0.0), quality="draft")
    on, _ = render_field(dof_scene(2.0), quality="draft")
    # background sharpness: gradient in a corner region away from the box
    def bg_grad(img) -> float:
        a = np.asarray(img.convert("L"), np.float32) / 255.0
        c = a[:40, :40]
        gy, gx = np.gradient(c)
        return round(float(np.sqrt(gx * gx + gy * gy).mean()), 4)
    out["dof"] = {"off": {**_stats(off), "bg_grad": bg_grad(off)}, "on": {**_stats(on), "bg_grad": bg_grad(on)}}
    off.save(ROOT / "outputs" / "ab_layers" / "dof_off.png"); on.save(ROOT / "outputs" / "ab_layers" / "dof_on.png")

    # 4. light bleed: dark scene with a bright emissive area
    def bleed_scene(bleed: float) -> dict:
        sc = _base({}, post={"grain": 0.0, "vignette": 0.0, "bloom": 0.0,
                             "camera": {"bleed": bleed, "dof": 0.0, "fill": 0.0, "micro_contrast": 0.0,
                                        "chromatic_aberration": 0.0, "flare": 0.0, "vignette": 0.0, "grain": 0.0}})
        sc["materials"]["dark"] = {"albedo": [0.08, 0.08, 0.10], "roughness": 0.8, "height": 0.02, "bevel": 0.5}
        sc["materials"]["lamp"] = {"albedo": [1.0, 0.85, 0.5], "roughness": 0.2, "height": 0.01, "bevel": 0.5,
                                   "emission": [1.0, 0.85, 0.5], "emission_strength": 6.0}
        sc["shapes"] = [{"type": "plane", "cx": 0.5, "cy": 0.5, "w": 1.02, "h": 1.02, "material": "dark", "z": 0},
                        {"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.06, "ry": 0.06, "material": "lamp", "z": 1}]
        sc["lights"] = [{"type": "ambient", "color": [0.3, 0.3, 0.35], "intensity": 0.25}]
        return sc

    off, _ = render_field(bleed_scene(0.0), quality="draft")
    on, _ = render_field(bleed_scene(0.25), quality="draft")
    out["bleed"] = {"off": _stats(off), "on": _stats(on)}
    off.save(ROOT / "outputs" / "ab_layers" / "bleed_off.png"); on.save(ROOT / "outputs" / "ab_layers" / "bleed_on.png")

    path = ROOT / "outputs" / "ab_layers" / "ab_layers_report.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
