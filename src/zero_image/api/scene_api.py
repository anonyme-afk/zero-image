"""High-level API for LLM-directed visual construction (scenes, renders, inspection, refinement)."""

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

from zero_image.jobs.manager import JobManager
from zero_image.visual.renderer import render_scene as run_render
from zero_image.visual.scene import (SceneError, SceneStore, apply_operations, new_scene,
                                     validate_scene)

QUALITY_SCALE = {"draft": 0.5, "standard": 1.0, "high": 1.5}
QUALITY_SHADOW = {"draft": 512, "standard": 768, "high": 1024}


def dsl_reference() -> dict[str, Any]:
    """Compact machine-readable reference of the scene DSL (returned by the MCP tool)."""
    return {
        "description": "ZERO-IMAGE declarative 3D scene DSL. A scene is a JSON object; the engine builds "
                       "triangle meshes from parametric generators, rasterises a z-buffered G-buffer, computes "
                       "shadows, planar water reflections, procedural sky, PBR-ish shading and post-processing.",
        "top_level_keys": ["name", "camera", "environment", "lights", "materials", "objects", "water", "post", "render"],
        "camera": {"position": "[x,y,z]", "target": "[x,y,z]", "up": "[x,y,z]", "fov": "vertical degrees 5..150",
                   "near": "0.05", "far": "300"},
        "units_and_axes": "Y is up. Units are arbitrary (1 ≈ metre). Angles in degrees (Euler XYZ).",
        "object": {
            "fields": {"id": "unique string", "type": "generator name", "params": "generator parameters",
                       "position": "[x,y,z]", "rotation": "[rx,ry,rz] degrees", "scale": "[sx,sy,sz]",
                       "material": "material name"},
            "generators": {
                "box": {"size": "[sx,sy,sz]", "center": "[x,y,z] (optional)"},
                "sphere": {"radius": "r", "segments": 24, "rings": 16, "radii": "[rx,ry,rz] optional"},
                "ellipsoid": {"radii": "[rx,ry,rz]", "segments": 24, "rings": 16},
                "cylinder": {"radius": "r_bottom", "radius_top": "r_top (optional)", "height": "h", "segments": 24, "caps": True},
                "cone": {"radius": "r", "height": "h", "segments": 24},
                "torus": {"major_radius": "R", "minor_radius": "r", "segments": 32, "rings": 16},
                "plane": {"width": "w", "depth": "d", "nx": 1, "nz": 1},
                "disc": {"radius": "r", "segments": 32},
                "heightfield": {"width": "w", "depth": "d", "nx": 32, "nz": 32, "heights": "optional 2D array (nz+1)x(nx+1)"},
                "lathe": {"profile": "[[r,y],...] revolved around Y", "segments": 24, "closed": False},
                "loft": {"sections": "[[[x,y,z],...ring1], [[x,y,z],...ring2], ...] equal ring sizes", "closed": True,
                         "cap_start": False, "cap_end": False},
                "tube": {"points": "[[x,y,z],...]", "radius": "r or radii list", "segments": 8, "closed": False},
                "extrude": {"polygon": "[[x,y],...] CCW polygon", "depth": "d along Z"},
                "mesh": {"vertices": "[[x,y,z],...]", "faces": "[[i,j,k],...]", "uvs": "optional", "smooth": True},
            },
        },
        "material_props": {"albedo": "[r,g,b] 0..1", "roughness": "0.02..1", "metallic": "0..1", "texture": "wood|planks|brick|stone|metal|rust|fabric|rope|terrain|mottle|noise|null",
                           "texture_scale": "1.0", "texture_tint": "[r,g,b]", "emission": "[r,g,b]", "emission_strength": "0..50",
                           "opacity": "0..1", "bump": "0..2", "ior": "1.5"},
        "light": {"type": "directional|point", "direction": "[x,y,z] (directional, from light to scene)", "position": "[x,y,z] (point)",
                  "color": "[r,g,b]", "intensity": "0..100 (suggested 1..5 directional, 5..50 point)", "shadows": True},
        "environment": {"sky": {"zenith": "[r,g,b]", "horizon": "[r,g,b]", "ground": "[r,g,b]", "sun_color": "[r,g,b]",
                                "sun_size": 0.03, "sun_glow": 0.55, "cloud_cover": "0..1", "cloud_color": "[r,g,b]",
                                "cloud_dark": "[r,g,b]", "cloud_scale": 1.0, "cloud_seed": 1.0},
                        "ambient": 0.38, "fog_density": 0.012, "fog_color": "[r,g,b]", "exposure": 1.0},
        "water": {"enabled": True, "level": 0.0, "center": "[x,z]", "size": "[w,d]", "resolution": "[96,96]",
                  "wave_height": 0.35, "wave_length": 5.0, "wave_speed": 0.6, "choppiness": 0.55,
                  "deep_color": "[r,g,b]", "shallow_color": "[r,g,b]", "foam": 0.55, "foam_color": "[r,g,b]",
                  "reflection": 0.85, "roughness": 0.07, "seed": 1.0},
        "post": {"bloom": 0.22, "bloom_threshold": 0.8, "vignette": 0.22, "grain": 0.012, "saturation": 1.05,
                 "contrast": 1.05, "sharpen": 0.25},
        "render": {"width": 768, "height": 432},
        "modify_scene_operations": [
            {"op": "add_object", "object": "{...}"},
            {"op": "remove_object", "id": "name"},
            {"op": "set_object", "id": "name", "changes": {"position": "[...]", "rotation": "[...]", "scale": "[...]", "material": "...", "params": {...}}},
            {"op": "set_material", "name": "wood", "props": {"roughness": 0.6}},
            {"op": "set_camera", "props": {"position": "[...]", "target": "[...]", "fov": 45}},
            {"op": "set_lighting", "lights": [...], "environment": {"ambient": 0.3, "sky": {...}}},
            {"op": "set_environment", "props": {"fog_density": 0.02, "sky": {"cloud_cover": 0.6}}},
            {"op": "set_water", "props": {"wave_height": 0.5}},
            {"op": "set_post", "props": {"bloom": 0.3}},
            {"op": "set_render", "props": {"width": 960, "height": 540}},
        ],
        "scene_programs": {
            "tool": "run_scene_program",
            "description": "Alternative to the JSON DSL: you write a sandboxed Python program (math module + safe builtins "
                           "only; no imports, no I/O, no dunder attributes) that assigns the scene dict to a variable named "
                           "`scene`. Use loops/functions to generate lofted hulls, lathe profiles, tubes, object arrays. "
                           "It runs in an isolated subprocess with a 10 s timeout and can render immediately (render=true).",
        },
        "workflow": [
            "1. build_scene with a complete scene (objects built from the generators above), or run_scene_program with a "
            "Python program that builds the same dict.",
            "2. render_scene -> returns the PNG image content + diagnostics (object coverage, luminance, warnings).",
            "3. inspect_render / diagnostics guide modifications: modify_scene or add_geometry/set_material/set_lighting/set_camera.",
            "4. render_scene again. Optionally refine_render (differentiable Gaussian-splat optimisation polish) and export_image.",
        ],
        "tips": [
            "All geometry is procedural: combine primitives, loft sections (hulls, fuselages), lathe profiles (bottles, barrels, masts), tubes (rails, ropes, rods).",
            "The camera looks from position towards target; Y is up. Put the camera outside your objects.",
            "Directional light direction points FROM the light TOWARDS the scene (e.g. sunset low sun: direction [0.5,-0.25,0.8] means light travels that way).",
            "Water renders only when water.enabled is true; objects below water.level are hidden by the z-buffer.",
            "Use materials with texture + roughness/metallic for wood, metal, glass (opacity), painted surfaces, fabric, ropes.",
        ],
    }


class SceneAPI:
    def __init__(self, output_dir: str | Path | None = None, max_workers: int = 1):
        if output_dir is None:
            output_dir = os.environ.get("ZERO_IMAGE_OUTPUT_DIR") or "outputs"
        self.output_dir = Path(output_dir)
        self.store = SceneStore(self.output_dir / "scenes")
        self.renders_dir = self.output_dir / "renders"
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.renders_dir / "index.json"
        self._lock = threading.Lock()
        self._renders: dict[str, dict[str, Any]] = {}
        if self.index_path.exists():
            try:
                self._renders = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self._renders = {}
        self.jobs = JobManager(max_workers=max_workers)

    # ------------------------------------------------------------------ helpers
    def _save_index(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._renders, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.index_path)

    def _scene_summary(self, scene: dict[str, Any]) -> dict[str, Any]:
        return {"scene_id": scene["scene_id"], "name": scene.get("name", ""), "objects": len(scene["objects"]),
                "materials": list(scene["materials"].keys()), "lights": len(scene["lights"]),
                "water": bool(scene["water"].get("enabled")), "render": scene["render"],
                "object_ids": [o["id"] for o in scene["objects"]]}

    def _get_render(self, render_id: str) -> dict[str, Any]:
        rec = self._renders.get(render_id)
        if rec is None:
            raise SceneError(f"unknown render id {render_id!r}")
        return rec

    # ------------------------------------------------------------------- status
    def get_engine_status(self) -> dict[str, Any]:
        try:
            import psutil
            vm = psutil.virtual_memory()
            mem = {"total_gb": round(vm.total / 1e9, 2), "available_gb": round(vm.available / 1e9, 2)}
        except Exception:  # noqa: BLE001
            mem = None
        return {
            "engine": "ZERO-IMAGE visual construction engine (scene DSL + software 3D renderer)",
            "version": __import__("zero_image").__version__,
            "available": True,
            "capabilities": ["build_scene", "run_scene_program", "modify_scene", "add_geometry", "set_material",
                             "set_lighting", "set_camera", "render_scene", "inspect_render", "refine_render",
                             "export_image", "get_scene", "get_scene_dsl_reference", "list_scenes", "list_renders",
                             "delete_scene"],
            "renderer": {"type": "software rasteriser (numpy)", "features": ["z-buffer G-buffer", "perspective camera",
                                                                              "near-plane clipping", "shadow maps (PCF)", "planar water reflection",
                                                                              "procedural sky + clouds", "procedural textures", "PBR-ish shading",
                                                                              "bloom / ACES tonemap / vignette / grain"],
                         "max_resolution": 1536},
            "differentiable_refinement": {"available": True, "method": "Gaussian-splat optimisation (SparseAdam, multi-scale, densification)"},
            "model_agnostic": True,
            "hardware": {"cuda_available": False, "memory": mem},
            "scenes": len(self.store.list()), "renders": len(self._renders),
            "active_jobs": self.jobs.active(),
            "output_dir": str(self.output_dir.resolve()),
        }

    # ------------------------------------------------------------------- scenes
    def build_scene(self, scene: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        data = dict(scene or {})
        if name:
            data["name"] = name
        sc = new_scene(data)
        sc["updated_at"] = sc["created_at"]
        self.store.save(sc)
        return {"status": "created", **self._scene_summary(sc)}

    def get_scene(self, scene_id: str) -> dict[str, Any]:
        return self.store.get(scene_id)

    def run_scene_program(self, code: str, name: str | None = None, *, render: bool = False,
                          width: int | None = None, height: int | None = None, quality: str = "standard",
                          time: float = 0.0, timeout: float = 10.0) -> dict[str, Any]:
        """Execute a sandboxed LLM-written scene program and persist the scene it builds."""
        from zero_image.visual.program import run_program_sandboxed
        scene_data, printed = run_program_sandboxed(code, timeout=timeout)
        if name:
            scene_data["name"] = name
        built = self.build_scene(scene_data)
        out: dict[str, Any] = {"status": "created", **built, "printed": printed}
        if render:
            res = self.render_scene(built["scene_id"], width=width, height=height, quality=quality, time=time)
            out["render_id"] = res["render_id"]
            out["path"] = res["path"]
            out["width"] = res["width"]
            out["height"] = res["height"]
            out["diagnostics"] = res["diagnostics"]
        return out

    def list_scenes(self) -> dict[str, Any]:
        return {"scenes": self.store.list()}

    def delete_scene(self, scene_id: str) -> dict[str, Any]:
        ok = self.store.delete(scene_id)
        return {"status": "deleted" if ok else "not_found", "scene_id": scene_id}

    def modify_scene(self, scene_id: str, operations: list[dict[str, Any]]) -> dict[str, Any]:
        sc = self.store.get(scene_id)
        new = apply_operations(sc, operations)
        new["scene_id"] = scene_id
        new["created_at"] = sc.get("created_at")
        new["updated_at"] = _time.time()
        self.store.save(new)
        return {"status": "modified", "operations_applied": len(operations), **self._scene_summary(new)}

    def add_geometry(self, scene_id: str, obj: dict[str, Any]) -> dict[str, Any]:
        return self.modify_scene(scene_id, [{"op": "add_object", "object": obj}])

    def set_material(self, scene_id: str, name: str, props: dict[str, Any]) -> dict[str, Any]:
        return self.modify_scene(scene_id, [{"op": "set_material", "name": name, "props": props}])

    def set_lighting(self, scene_id: str, lights: list[dict[str, Any]] | None = None,
                     environment: dict[str, Any] | None = None) -> dict[str, Any]:
        op: dict[str, Any] = {"op": "set_lighting"}
        if lights is not None:
            op["lights"] = lights
        if environment is not None:
            op["environment"] = environment
        return self.modify_scene(scene_id, [op])

    def set_camera(self, scene_id: str, props: dict[str, Any]) -> dict[str, Any]:
        return self.modify_scene(scene_id, [{"op": "set_camera", "props": props}])

    # ------------------------------------------------------------------- renders
    def render_scene(self, scene_id: str, *, width: int | None = None, height: int | None = None,
                     quality: str = "standard", time: float = 0.0) -> dict[str, Any]:
        sc = self.store.get(scene_id)
        q = (quality or "standard").lower()
        if q not in QUALITY_SCALE:
            raise SceneError(f"unknown quality {quality!r}; use draft, standard or high")
        rw = int(width or sc["render"]["width"])
        rh = int(height or sc["render"]["height"])
        scale = QUALITY_SCALE[q]
        if width is None and height is None and scale != 1.0:
            rw, rh = int(round(rw * scale / 4) * 4), int(round(rh * scale / 4) * 4)
        rw = max(64, min(1536, rw)); rh = max(64, min(1536, rh))
        res = run_render(sc, width=rw, height=rh, time_s=float(time), shadow_size=QUALITY_SHADOW[q])
        rid = "render_" + secrets.token_hex(5)
        path = self.renders_dir / f"{rid}.png"
        res.image.save(path)
        rec = {
            "render_id": rid, "scene_id": scene_id, "path": str(path.resolve()), "width": rw, "height": rh,
            "quality": q, "time": float(time), "created_at": _time.time(), "kind": "render",
            "diagnostics": res.diagnostics, "scene_name": sc.get("name", ""),
        }
        with self._lock:
            self._renders[rid] = rec
            self._save_index()
        return {"status": "rendered", "render_id": rid, "path": rec["path"], "width": rw, "height": rh,
                "diagnostics": res.diagnostics, "scene_id": scene_id}

    def inspect_render(self, render_id: str) -> dict[str, Any]:
        rec = self._get_render(render_id)
        p = Path(rec["path"])
        return {"render_id": render_id, "scene_id": rec.get("scene_id"), "path": rec["path"], "exists": p.exists(),
                "width": rec["width"], "height": rec["height"], "diagnostics": rec.get("diagnostics", {}),
                "created_at": rec.get("created_at"), "kind": rec.get("kind")}

    def list_renders(self, scene_id: str | None = None, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            items = sorted(self._renders.values(), key=lambda r: -r.get("created_at", 0))
        if scene_id:
            items = [r for r in items if r.get("scene_id") == scene_id]
        out = [{"render_id": r["render_id"], "scene_id": r.get("scene_id"), "width": r["width"], "height": r["height"],
                "created_at": r.get("created_at"), "kind": r.get("kind"), "path": r["path"]} for r in items[: max(1, min(100, limit))]]
        return {"count": len(out), "renders": out}

    def export_image(self, render_id: str, output_format: str = "png") -> dict[str, Any]:
        rec = self._get_render(render_id)
        fmt = (output_format or "png").lower()
        if fmt == "jpg":
            fmt = "jpeg"
        if fmt not in ("png", "jpeg", "webp"):
            raise SceneError("output_format must be png, jpeg or webp")
        src = Path(rec["path"])
        if not src.exists():
            raise SceneError(f"render file missing: {rec['path']}")
        img = Image.open(src).convert("RGB")
        dst = src.with_suffix("." + ("jpg" if fmt == "jpeg" else fmt))
        if fmt == "jpeg":
            img.save(dst, format="JPEG", quality=93)
        elif fmt == "webp":
            img.save(dst, format="WEBP", quality=93)
        else:
            if dst != src:
                img.save(dst, format="PNG")
        return {"status": "exported", "render_id": render_id, "format": fmt, "path": str(dst.resolve()),
                "width": img.width, "height": img.height}

    def refine_render(self, render_id: str, quality: str = "high", mode: str = "supersample") -> dict[str, Any]:
        """Refine a stored render.

        mode="supersample" (default): re-renders the persistent scene at a higher resolution
        (2x for quality="high", 3x for "ultra", supersampled buffer capped at 3072 px) and downsamples with Lanczos —
        real supersampled anti-aliasing of the 3D render.
        mode="splat": experimental differentiable Gaussian-splat optimisation (SparseAdam) of the image.
        """
        rec = self._get_render(render_id)
        src = Path(rec["path"])
        if not src.exists():
            raise SceneError(f"render file missing: {rec['path']}")
        W, H = int(rec["width"]), int(rec["height"])
        q = (quality or "high").lower()
        md = (mode or "supersample").lower()
        base_img = Image.open(src).convert("RGB")
        if md == "splat":
            from zero_image.generation.refinement import RefinementConfig, refine_image
            from zero_image.generation.text_to_image import REFINE_TIERS
            if q not in REFINE_TIERS or REFINE_TIERS[q] is None:
                raise SceneError("splat refine quality must be fast, balanced, high or ultra")
            tier = REFINE_TIERS[q]
            cfg = RefinementConfig(width=W, height=H, steps=int(tier["steps"]), n_initial=int(tier["n_initial"]),
                                   n_max=int(tier["n_max"]), sharpness=float(tier["sharpness"]), seed=0)
            res = refine_image(base_img, cfg)
            img, metrics, kind = res.image, res.metrics, "refined_splat"
        elif md == "supersample":
            if q not in ("high", "ultra"):
                raise SceneError("supersample refine quality must be high (2x) or ultra (3x)")
            sc = self.store.get(rec["scene_id"])
            factor = 2 if q == "high" else 3
            factor = max(1, min(factor, 3072 // max(W, H) or 1))
            rw, rh = W * factor, H * factor
            if rw < 64 or rh < 64:
                factor = 1; rw, rh = W, H
            res = run_render(sc, width=rw, height=rh, time_s=float(rec.get("time", 0.0)),
                             shadow_size=min(2048, 768 * factor))
            img = res.image.resize((W, H), Image.LANCZOS)
            a = np.asarray(base_img, dtype=np.float32) / 255.0
            b = np.asarray(img, dtype=np.float32) / 255.0
            mse = float(np.mean((a - b) ** 2))
            psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
            def _edge(x):
                l = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
                return float(np.abs(np.diff(l, axis=1)).mean() + np.abs(np.diff(l, axis=0)).mean())
            metrics = {"width": W, "height": H, "supersample_factor": factor, "render_width": rw,
                       "render_height": rh, "psnr_vs_original": round(psnr, 2),
                       "edge_original": round(_edge(a), 4), "edge_refined": round(_edge(b), 4),
                       "render_seconds": round(float(res.elapsed), 2)}
            kind = "refined_aa"
        else:
            raise SceneError("refine mode must be supersample or splat")
        rid = "refined_" + secrets.token_hex(5)
        path = self.renders_dir / f"{rid}.png"
        img.save(path)
        newrec = {"render_id": rid, "scene_id": rec.get("scene_id"), "path": str(path.resolve()), "width": W,
                  "height": H, "quality": q, "mode": md, "created_at": _time.time(), "kind": kind,
                  "source_render_id": render_id,
                  "diagnostics": {**rec.get("diagnostics", {}), "refinement": metrics},
                  "scene_name": rec.get("scene_name", "")}
        with self._lock:
            self._renders[rid] = newrec
            self._save_index()
        return {"status": "refined", "render_id": rid, "source_render_id": render_id, "path": newrec["path"],
                "mode": md, "refinement": metrics, "diagnostics": newrec["diagnostics"]}

    # --------------------------------------------------------------------- jobs
    def get_generation_status(self, job_id: str) -> dict[str, Any]:
        if job_id in self._renders:
            r = self._renders[job_id]
            return {"id": job_id, "status": "completed", "kind": r.get("kind"), "render_id": job_id,
                    "path": r["path"], "diagnostics": r.get("diagnostics", {})}
        try:
            return self.jobs.get(job_id).to_dict(include_messages=True)
        except Exception:  # noqa: BLE001
            return {"id": job_id, "status": "unknown", "error": "unknown job/render id"}

    def cancel_generation(self, job_id: str) -> dict[str, Any]:
        try:
            return self.jobs.cancel(job_id)
        except Exception:  # noqa: BLE001
            return {"job_id": job_id, "status": "unknown", "error": "unknown job id (scene renders are synchronous)"}
