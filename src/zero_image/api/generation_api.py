"""Generation API — the text-to-image core of ZERO-IMAGE (v0.6).

The default workflow is deliberately free of reference photos, image search and compositing:

    prompt → LLM authors a visual program / field scene → ZERO-IMAGE constructs + renders → PNG

Two ways to supply the visual representation:

* ``scene``   — a continuous-field 2D scene dict (see :mod:`zero_image.visual.field2d`);
* ``program`` — a sandboxed Python program that assigns ``scene`` (loops, helpers, parameters).

If neither is supplied the deterministic keyword compiler (:mod:`zero_image.paint.prompt_compile`)
builds a heuristic scene from the prompt, so the tool never returns nothing — the returned
``quality_path`` field says which path was used ("llm-program", "llm-scene" or "heuristic").

Generations are persistent (``gen_<id>``): each refinement stores a new revision and PNG.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time as _time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from zero_image.paint.anatomy import head_scene
from zero_image.paint.prompt_compile import compile_prompt
from zero_image.visual.field2d import (FieldError, render_field, run_field_program, validate_field_scene)
from zero_image.visual.sdf import SdfError, render_sdf, run_sdf_program, validate_sdf_scene

QUALITY_PRESETS = {"draft": {"aa": 1}, "standard": {"aa": 2}, "high": {"aa": 3}}


class GenerationError(ValueError):
    """Raised for generation workflow errors."""


def field_reference() -> dict[str, Any]:
    """Reference for the continuous-field 2D scene DSL used by generate_image."""
    return {
        "sandbox_helpers": "Scene programs run with `fl` = zero_image.visual.field_library: compose(name,w,h,bg,parts,lights,post,render), "
                           "sky_day/sky_sunset/sky_night/sky_storm/sky_underwater, light_day/light_sunset/light_night/light_storm, "
                           "camera_post(**kw), mountains(base,amp,layers), sea(horizon,material,sunset), boat(cx,cy,scale), "
                           "forest(base,count,seed), city_night(horizon,count,seed), castle(cx,base,scale), sports_car(cx,cy,scale,color), "
                           "spaceship(cx,cy,scale), library_interior(vanishing), underwater_reef(), anime_bust(cx,cy,size,hair), "
                           "dog_bust(cx,cy,size,coat). Each part returns {materials, shapes, z}; compose merges them.",
        "description": "Continuous-field 2D scene: shapes are signed-distance fields shaded as raised surfaces "
                       "under directional/point/ambient lights (diffuse + GGX specular + rim, cast shadows, "
                       "ambient occlusion, micro-noise, DOF, bloom, filmic tone-map, grain). 2D, not 3D.",
        "top_level": ["name", "width", "height", "background", "materials", "shapes", "lights", "post", "render"],
        "background": {"type": "solid | linear | radial | asset_sky",
                       "asset_sky": {"top": "rgb", "mid": "rgb", "low": "rgb", "horizon": 0.62,
                                     "sun": "[x,y] optional", "sun_radius": 0.05, "sun_color": "rgb",
                                     "clouds": 0.0, "cloud_color": "rgb"},
                       "linear": {"colors": "[[r,g,b],...]", "p0": "[x,y]", "p1": "[x,y]"},
                       "radial": {"colors": "...", "center": "[x,y]", "radii": "[rx,ry]"}},
        "materials": {"name": {"albedo": "rgb", "roughness": "0.03..1", "metallic": "0..1", "height": "0..1 relief",
                               "bevel": "0..1 (rounded profile)", "opacity": "0..1", "emission": "rgb",
                               "emission_strength": "0..50", "noise": "0..1 micro-detail", "noise_scale": "0.1..200",
                               "noise_color": "rgb", "specular": "0..3", "depth": "signed DOF layer",
                               "blur": "px softness of the layer (fake DOF)",
                               "fiber": "0..6 anisotropic fiber density (fur, hair, grass, wool)",
                               "fiber_length": "2..64 px strand length", "fiber_width": "0.5..4 px",
                               "fiber_flow": "radial | down | up | angle:<deg>",
                               "fiber_origin": "[x,y] normalised, radial flow centre",
                               "fiber_tint": "rgb strand colour multiplier",
                               "fiber_sheen": "0..3 Kajiya-Kay-like highlight along the key light",
                               "tex": "procedural quilted texture: wood | marble | fabric | ripple | stone | "
                                      "bark | sand | cloud | leaf | water (Efros-Freeman quilting of a "
                                      "procedural tile, training-free)",
                               "tex_scale": "0.2..40 tiles across the frame", "tex_strength": "0..1.5",
                               "tex_seed": "int",
                               "bump": "0..6 bump-mapping strength from the tex luminance gradient (real relief)",
                               "sss": "0..1 subsurface wrap lighting (skin, wax, marble) with warm terminator"}},
        "shapes": {"common": {"type": "ellipse|box|capsule|polygon|plane|noise", "material": "name", "z": "order",
                              "opacity": "0..1", "soft": "0..0.5 blur radius (normalised)", "angle": "deg"},
                   "ellipse": {"cx": "0..1", "cy": "0..1", "rx": "width fraction", "ry": "height fraction"},
                   "box": {"cx": "..", "cy": "..", "w": "..", "h": "..", "round": "0..1 corner rounding"},
                   "capsule": {"points": "[[x,y],...]", "width": "thickness", "closed": "bool"},
                   "polygon": {"points": "[[x,y],...] (>=3)"},
                   "plane": {"cx": "..", "cy": "..", "w": "..", "h": ".."},
                   "noise": {"scale": "..", "octaves": "1..8", "amount": "0..2", "seed": "..", "contrast": ".."}},
        "lights": [{"type": "directional", "direction": "[dx,dy,dz] (x right, y down, z toward viewer)",
                    "color": "rgb", "intensity": "0..100"},
                   {"type": "point", "position": "[x,y]", "height": "0.35", "radius": "0.15", "color": "rgb",
                    "intensity": ".."},
                   {"type": "ambient", "color": "rgb", "intensity": ".."}],
        "post": {"exposure": 1.0, "contrast": 1.0, "saturation": 1.05, "temperature": 0.0, "bloom": 0.2,
                 "bloom_threshold": 0.72, "vignette": 0.25, "grain": 0.012, "dof": 0.0, "fog": 0.0,
                 "fog_color": "rgb",
                 "camera": "false | true | {fill, micro_contrast, chromatic_aberration, flare, vignette, grain, "
                           "dof, focus, bleed} — "
                           "photographic camera pass: ACES filmic tonemap, shadow fill, local micro-contrast, "
                           "radial chromatic aberration, lens flare, cos^4 optical vignette, sensor grain. "
                           "When camera is on, set post.vignette/grain to 0 (the camera pass does them)."},
        "render": {"aa": "1..3 supersampling", "soft_shadows": True, "shadow_steps": 24},
        "tips": ["A shape is a raised relief: height 0.03-0.08 + bevel 0.8-0.95 reads as a rounded body; "
                 "height 0.005-0.015 reads as cloth/paper.",
                 "Use several overlapping shapes with z order for organic forms; use soft 0.003-0.01 to blur edges.",
                 "Lights: one strong directional (intensity 3-4) + a weak cool ambient (0.3-0.5) gives contrast. "
                 "A point light adds a rim/kicker.",
                 "Colours: keep albedo in 0.05-0.9 (never pure white/black) — the tone-map does the rest.",
                 "Photorealism: set post.camera=true (ACES + lens + sensor), add fiber to fur/hair/grass/wool "
                 "materials, give materials noise 0.2-0.4 for micro-detail, and avoid flat backgrounds "
                 "(use radial/asset_sky gradients).",
                 "Textures: material tex='wood'|'marble'|'fabric'|'ripple'|'stone'|'bark'|'sand'|'cloud'|'leaf'|'water' "
                 "multiplies albedo with a quilted procedural texture (tex_scale, tex_strength)."],
        "example": {
            "width": 512, "height": 384,
            "background": {"type": "asset_sky", "horizon": 0.62, "sun": [0.6, 0.58], "sun_radius": 0.05, "clouds": 0.4},
            "materials": {"skin": {"albedo": [0.8, 0.6, 0.48], "roughness": 0.45, "height": 0.05, "bevel": 0.9}},
            "shapes": [{"type": "ellipse", "cx": 0.5, "cy": 0.45, "rx": 0.14, "ry": 0.18, "material": "skin"}],
            "lights": [{"type": "directional", "direction": [-0.5, -0.45, -0.7], "color": [1.0, 0.88, 0.72], "intensity": 3.2}],
            "post": {"exposure": 1.0, "bloom": 0.2, "vignette": 0.25, "grain": 0.012}},
    }


class GenerationAPI:
    def __init__(self, output_dir: str | Path | None = None):
        if output_dir is None:
            output_dir = os.environ.get("ZERO_IMAGE_OUTPUT_DIR") or "outputs"
        self.output_dir = Path(output_dir)
        self.root = self.output_dir / "generations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        if self.index_path.exists():
            try:
                self._records = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self._records = {}

    # ------------------------------------------------------------------ persistence
    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._records, indent=1), encoding="utf-8")
        tmp.replace(self.index_path)

    def _new_id(self) -> str:
        return "gen_" + secrets.token_hex(5)

    # ------------------------------------------------------------------ core
    def _resolve_scene(self, prompt: str, width: int, height: int, seed: int, scene: Any, program: Any,
                       renderer: str, portrait: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
        if portrait is not None:
            if not isinstance(portrait, dict):
                raise GenerationError("portrait must be an object of anatomy parameters")
            params = dict(portrait)
            params.setdefault("width", width)
            params.setdefault("height", height)
            params.setdefault("seed", seed)
            try:
                return head_scene(**params), "llm-portrait"
            except TypeError as exc:
                raise GenerationError(f"unknown portrait parameter: {exc}") from exc
        if program is not None:
            if not isinstance(program, str) or not program.strip():
                raise GenerationError("program must be a non-empty string")
            try:
                sc, _printed = (run_sdf_program(program) if renderer == "sdf" else run_field_program(program))
            except (FieldError, SdfError) as exc:
                raise GenerationError(str(exc)) from exc
            return sc, "llm-program"
        if scene is not None:
            if not isinstance(scene, dict):
                raise GenerationError("scene must be an object")
            sc = dict(scene)
            sc.setdefault("width", width)
            sc.setdefault("height", height)
            return sc, "llm-scene"
        sc = compile_prompt(prompt, width=width, height=height, seed=seed)
        return sc, "heuristic"

    def generate_image(self, prompt: str, *, width: int = 576, height: int = 384, quality: str = "standard",
                       seed: int = 0, scene: dict[str, Any] | None = None, program: str | None = None,
                       renderer: str = "field", portrait: dict[str, Any] | None = None) -> dict[str, Any]:
        """Create a persistent generation: prompt → (LLM program/scene or heuristic) → PNG."""
        prompt = str(prompt or "").strip()
        if not prompt:
            raise GenerationError("prompt is required")
        if quality not in QUALITY_PRESETS:
            raise GenerationError("quality must be draft, standard or high")
        renderer = str(renderer or "field").lower()
        if renderer not in ("field", "sdf"):
            raise GenerationError("renderer must be 'field' (2D continuous fields) or 'sdf' (implicit 3D, optional)")
        width = int(np.clip(int(width), 64, 1024))
        height = int(np.clip(int(height), 64, 1024))
        t0 = _time.time()
        sc, path_kind = self._resolve_scene(prompt, width, height, int(seed), scene, program, renderer, portrait)
        if program is None and scene is not None:
            pass
        if path_kind != "heuristic":
            # an LLM-supplied scene without explicit size: honour the requested width/height
            if scene is not None and program is None:
                sc.setdefault("width", width)
                sc.setdefault("height", height)
        gid = self._new_id()
        rec = self._render_into(gid, prompt, sc, quality, int(seed), renderer, path_kind, program, scene,
                                revision=0, note=("" if path_kind != "heuristic" else
                                                  "heuristic keyword compiler (no LLM program supplied)"))
        rec["seconds"] = round(_time.time() - t0, 2)
        with self._lock:
            self._records[gid] = rec
            self._save()
        return {"status": "generated", **rec}

    def _render_into(self, gid: str, prompt: str, sc: dict[str, Any], quality: str, seed: int, renderer: str,
                     path_kind: str, program: str | None, scene: dict[str, Any] | None, revision: int,
                     note: str = "") -> dict[str, Any]:
        folder = self.root / gid
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if renderer == "sdf":
                img, diag = render_sdf(sc, quality=quality, seed=seed)
            else:
                img, diag = render_field(sc, quality=quality, seed=seed)
        except (FieldError, SdfError) as exc:
            raise GenerationError(str(exc)) from exc
        png_path = folder / f"v{revision:03d}.png"
        img.save(png_path)
        (folder / f"v{revision:03d}_scene.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
        if program:
            (folder / f"v{revision:03d}_program.py").write_text(program, encoding="utf-8")
        prev = self._records.get(gid)
        history = list(prev.get("history", [])) if prev else []
        history.append({"revision": revision, "png": str(png_path.resolve()), "quality": quality, "seed": seed,
                        "path": path_kind, "diagnostics": {k: v for k, v in diag.items() if k != "ascii_preview"},
                        "at": _time.time()})
        rec = {"generation_id": gid, "prompt": prompt, "width": int(diag["width"]), "height": int(diag["height"]),
               "quality": quality, "seed": seed, "renderer": renderer, "quality_path": path_kind,
               "revision": revision, "path": str(png_path.resolve()), "diagnostics": {k: v for k, v in diag.items() if k != "ascii_preview"},
               "ascii_preview": diag.get("ascii_preview", ""), "note": note,
               "scene": (scene if scene is not None else sc) if path_kind != "llm-program" else None,
               "history": history, "updated_at": _time.time()}
        if path_kind == "llm-program":
            rec["program"] = program
        return rec

    def refine_image(self, generation_id: str, *, scene: dict[str, Any] | None = None,
                     program: str | None = None, portrait: dict[str, Any] | None = None,
                     width: int | None = None, height: int | None = None,
                     quality: str | None = None, seed: int | None = None) -> dict[str, Any]:
        """Re-render an existing generation with a modified scene/program, keeping the history."""
        rec = self._records.get(generation_id)
        if rec is None:
            raise GenerationError(f"unknown generation id {generation_id!r}")
        if scene is None and program is None and portrait is None:
            raise GenerationError("refine_image needs a new scene, program or portrait")
        q = quality or rec["quality"]
        if q not in QUALITY_PRESETS:
            raise GenerationError("quality must be draft, standard or high")
        renderer = rec.get("renderer", "field")
        sd = int(seed if seed is not None else rec["seed"])
        w = int(width or rec["width"])
        h = int(height or rec["height"])
        if portrait is not None:
            sc, kind = self._resolve_scene(rec["prompt"], w, h, sd, None, None, renderer, portrait)
        elif program is not None:
            sc, kind = self._resolve_scene(rec["prompt"], w, h, sd, None, program, renderer)
        else:
            sc = dict(scene)
            sc.setdefault("width", w)
            sc.setdefault("height", h)
            kind = "llm-scene"
        rev = int(rec["revision"]) + 1
        new = self._render_into(generation_id, rec["prompt"], sc, q, sd, renderer, kind, program,
                                 (scene if scene is not None else None), revision=rev)
        new["history"] = rec.get("history", []) + new["history"][-1:]
        with self._lock:
            self._records[generation_id] = new
            self._save()
        return {"status": "refined", **new}

    def get_generation(self, generation_id: str) -> dict[str, Any]:
        rec = self._records.get(generation_id)
        if rec is None:
            raise GenerationError(f"unknown generation id {generation_id!r}")
        return {"status": "ok", **rec}

    def list_generations(self, limit: int = 20) -> dict[str, Any]:
        items = sorted(self._records.values(), key=lambda r: r.get("updated_at", 0), reverse=True)[: int(limit)]
        return {"count": len(items), "generations": [
            {k: r.get(k) for k in ("generation_id", "prompt", "width", "height", "quality", "quality_path",
                                   "revision", "path", "updated_at")} for r in items]}

    def export_generation(self, generation_id: str, output_format: str = "png") -> dict[str, Any]:
        rec = self._records.get(generation_id)
        if rec is None:
            raise GenerationError(f"unknown generation id {generation_id!r}")
        fmt = str(output_format).lower()
        if fmt not in ("png", "jpg", "jpeg", "webp"):
            raise GenerationError("output_format must be png, jpg or webp")
        src = Path(rec["path"])
        if not src.exists():
            raise GenerationError(f"image file missing: {src}")
        out_dir = self.output_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{generation_id}_r{int(rec['revision']):03d}.{('jpg' if fmt == 'jpeg' else fmt)}"
        img = Image.open(src).convert("RGB")
        if fmt in ("jpg", "jpeg", "webp"):
            img.save(dst, quality=95)
        else:
            img.save(dst)
        return {"status": "exported", "generation_id": generation_id, "path": str(dst.resolve()), "format": fmt}

    def get_reference(self) -> dict[str, Any]:
        return field_reference()
