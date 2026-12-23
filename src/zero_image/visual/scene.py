"""Declarative 3D scene specification (JSON DSL) with validation and patch operations.

A scene is a plain JSON-serialisable document:

    {
      "name": "fishing boat at sunset",
      "camera": {"position": [0, 1.8, -7], "target": [0, 0.8, 0], "fov": 50},
      "environment": {"sky": {...}, "ambient": 0.35, "fog_density": 0.012, ...},
      "lights": [{"type": "directional", "direction": [...], "color": [1, .6, .3], "intensity": 3.2}],
      "materials": {"wood": {"albedo": [0.4, 0.25, 0.12], "roughness": 0.75, "texture": "wood", ...}},
      "objects": [{"id": "hull", "type": "loft", "params": {"sections": [...]}, "position": [...],
                   "rotation": [...], "scale": [1,1,1], "material": "wood"}],
      "water": {"enabled": true, "level": 0.0, ...},
      "post": {"bloom": 0.25, "vignette": 0.25, ...},
      "render": {"width": 768, "height": 432}
    }
"""

from __future__ import annotations

import copy
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from zero_image.visual.meshgen import GENERATORS

MAX_OBJECTS = 600
MAX_RENDER_SIDE = 1536
_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

DEFAULT_MATERIAL: dict[str, Any] = {
    "albedo": [0.7, 0.7, 0.7], "roughness": 0.7, "metallic": 0.0, "texture": None, "texture_scale": 1.0,
    "emission": [0.0, 0.0, 0.0], "emission_strength": 0.0, "opacity": 1.0, "bump": 0.0,
    "texture_tint": [1.0, 1.0, 1.0], "ior": 1.5,
}

DEFAULT_SKY: dict[str, Any] = {
    "zenith": [0.12, 0.28, 0.62], "horizon": [0.78, 0.84, 0.92], "ground": [0.22, 0.23, 0.25],
    "sun_color": [1.0, 0.93, 0.8], "sun_size": 0.03, "sun_glow": 0.55,
    "cloud_cover": 0.35, "cloud_color": [1.0, 1.0, 1.0], "cloud_dark": [0.45, 0.48, 0.55],
    "cloud_scale": 1.0, "cloud_seed": 1.0,
}

DEFAULT_ENVIRONMENT: dict[str, Any] = {
    "sky": DEFAULT_SKY, "ambient": 0.38, "fog_density": 0.012, "fog_color": [0.72, 0.80, 0.90],
    "exposure": 1.0, "sky_rotation": 0.0,
}

DEFAULT_CAMERA: dict[str, Any] = {
    "position": [0.0, 2.0, -6.0], "target": [0.0, 0.8, 0.0], "up": [0.0, 1.0, 0.0],
    "fov": 45.0, "near": 0.05, "far": 300.0,
}

DEFAULT_LIGHT: dict[str, Any] = {
    "type": "directional", "direction": [0.4, -0.6, 0.5], "color": [1.0, 0.95, 0.85], "intensity": 2.6,
    "shadows": True, "position": [0.0, 10.0, 0.0], "radius": 0.15,
}

DEFAULT_WATER: dict[str, Any] = {
    "enabled": False, "level": 0.0, "center": [0.0, 0.0], "size": [120.0, 120.0], "resolution": [96, 96],
    "wave_height": 0.35, "wave_length": 5.0, "wave_speed": 0.6, "choppiness": 0.55,
    "deep_color": [0.02, 0.09, 0.14], "shallow_color": [0.05, 0.24, 0.27], "foam": 0.55,
    "foam_color": [0.95, 0.97, 1.0], "reflection": 0.85, "roughness": 0.07, "seed": 1.0,
}

DEFAULT_POST: dict[str, Any] = {
    "bloom": 0.22, "bloom_threshold": 0.8, "vignette": 0.22, "grain": 0.012, "saturation": 1.05,
    "contrast": 1.05, "sharpen": 0.25,
}

DEFAULT_RENDER: dict[str, Any] = {"width": 768, "height": 432}


class SceneError(ValueError):
    """Raised when a scene specification is invalid."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _check_color(v, name: str, lo: float = 0.0, hi: float = 4.0) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise SceneError(f"{name} must be [r,g,b]")
    out = [float(x) for x in v]
    if any(x < lo or x > hi for x in out):
        raise SceneError(f"{name} components must be in [{lo},{hi}]")
    return out


def _check_vec3(v, name: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise SceneError(f"{name} must be [x,y,z]")
    return [float(x) for x in v]


def validate_material(name: str, props: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(props, dict):
        raise SceneError(f"material {name!r} must be an object")
    m = _deep_merge(DEFAULT_MATERIAL, props)
    m["albedo"] = _check_color(m["albedo"], f"material {name}.albedo")
    m["emission"] = _check_color(m["emission"], f"material {name}.emission")
    m["texture_tint"] = _check_color(m["texture_tint"], f"material {name}.texture_tint")
    for key, lo, hi in (("roughness", 0.02, 1.0), ("metallic", 0.0, 1.0), ("opacity", 0.0, 1.0),
                        ("emission_strength", 0.0, 50.0), ("texture_scale", 0.01, 200.0), ("bump", 0.0, 2.0),
                        ("ior", 1.0, 3.0)):
        try:
            m[key] = float(m[key])
        except Exception as exc:  # noqa: BLE001
            raise SceneError(f"material {name}.{key} must be a number") from exc
        if not (lo <= m[key] <= hi):
            raise SceneError(f"material {name}.{key} must be in [{lo},{hi}]")
    if m["texture"] is not None and not isinstance(m["texture"], str):
        raise SceneError(f"material {name}.texture must be a string or null")
    return m


def validate_object(obj: dict[str, Any], materials: dict[str, Any], seen: set[str]) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise SceneError("object must be an object")
    oid = str(obj.get("id") or f"obj_{len(seen)}")
    if not _ID_RE.match(oid):
        raise SceneError(f"invalid object id {oid!r} (use letters, digits, _ or -)")
    if oid in seen:
        raise SceneError(f"duplicate object id {oid!r}")
    seen.add(oid)
    typ = obj.get("type")
    if typ not in GENERATORS:
        raise SceneError(f"object {oid}: unknown type {typ!r}. Available: {', '.join(sorted(GENERATORS))}")
    params = obj.get("params") or {}
    if not isinstance(params, dict):
        raise SceneError(f"object {oid}: params must be an object")
    mat = obj.get("material", "default")
    if mat not in materials:
        raise SceneError(f"object {oid}: unknown material {mat!r}")
    out = {
        "id": oid, "type": typ, "params": copy.deepcopy(params),
        "position": _check_vec3(obj.get("position", [0, 0, 0]), f"object {oid}.position"),
        "rotation": _check_vec3(obj.get("rotation", [0, 0, 0]), f"object {oid}.rotation"),
        "scale": _check_vec3(obj.get("scale", [1, 1, 1]), f"object {oid}.scale"),
        "material": mat,
    }
    if any(abs(s) < 1e-6 for s in out["scale"]):
        raise SceneError(f"object {oid}: scale components cannot be zero")
    return out


def validate_scene(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise SceneError("scene must be a JSON object")
    scene: dict[str, Any] = {"name": str(data.get("name", "scene"))[:120]}
    cam = _deep_merge(DEFAULT_CAMERA, data.get("camera"))
    cam["position"] = _check_vec3(cam["position"], "camera.position")
    cam["target"] = _check_vec3(cam["target"], "camera.target")
    cam["up"] = _check_vec3(cam["up"], "camera.up")
    cam["fov"] = float(cam["fov"])
    cam["near"] = float(cam["near"])
    cam["far"] = float(cam["far"])
    if not (5 <= cam["fov"] <= 150):
        raise SceneError("camera.fov must be in [5,150]")
    if not (0.001 <= cam["near"] < cam["far"] <= 5000):
        raise SceneError("camera near/far invalid")
    scene["camera"] = cam

    env = _deep_merge(DEFAULT_ENVIRONMENT, data.get("environment"))
    env["sky"] = _deep_merge(DEFAULT_SKY, env.get("sky") if isinstance(env.get("sky"), dict) else {})
    for k in ("zenith", "horizon", "ground", "sun_color", "cloud_color", "cloud_dark", "fog_color"):
        if k in env["sky"]:
            env["sky"][k] = _check_color(env["sky"][k], f"environment.sky.{k}")
        elif k in env:
            env[k] = _check_color(env[k], f"environment.{k}")
    env["ambient"] = float(env["ambient"])
    env["fog_density"] = max(0.0, float(env["fog_density"]))
    env["exposure"] = float(env["exposure"])
    scene["environment"] = env

    lights_in = data.get("lights")
    if lights_in is None:
        lights_in = [{"type": "directional", "direction": [0.45, -0.65, 0.55], "color": [1.0, 0.95, 0.86], "intensity": 2.6}]
    if not isinstance(lights_in, list) or not (1 <= len(lights_in) <= 12):
        raise SceneError("lights must be a list of 1..12 lights")
    lights = []
    for i, li in enumerate(lights_in):
        l = _deep_merge(DEFAULT_LIGHT, li)
        l["type"] = str(l["type"]).lower()
        if l["type"] not in ("directional", "point"):
            raise SceneError(f"light {i}: type must be directional or point")
        l["color"] = _check_color(l["color"], f"light {i}.color", 0.0, 2.0)
        l["intensity"] = float(l["intensity"])
        if l["intensity"] < 0 or l["intensity"] > 100:
            raise SceneError(f"light {i}: intensity must be in [0,100]")
        l["direction"] = _check_vec3(l["direction"], f"light {i}.direction")
        l["position"] = _check_vec3(l["position"], f"light {i}.position")
        l["shadows"] = bool(l.get("shadows", True))
        lights.append(l)
    scene["lights"] = lights

    mats_in = data.get("materials") or {}
    if not isinstance(mats_in, dict):
        raise SceneError("materials must be an object")
    materials = {"default": validate_material("default", DEFAULT_MATERIAL)}
    for name, props in mats_in.items():
        if not _ID_RE.match(str(name)):
            raise SceneError(f"invalid material name {name!r}")
        materials[name] = validate_material(name, props)
    scene["materials"] = materials

    objs_in = data.get("objects") or []
    if not isinstance(objs_in, list) or len(objs_in) > MAX_OBJECTS:
        raise SceneError(f"objects must be a list of at most {MAX_OBJECTS} objects")
    seen: set[str] = set()
    scene["objects"] = [validate_object(o, materials, seen) for o in objs_in]

    water = _deep_merge(DEFAULT_WATER, data.get("water"))
    water["enabled"] = bool(water.get("enabled", False))
    water["level"] = float(water["level"])
    water["size"] = [float(water["size"][0]), float(water["size"][1])]
    res = water.get("resolution", [96, 96])
    water["resolution"] = [int(max(8, min(220, res[0]))), int(max(8, min(220, res[1])))]
    for k, lo, hi in (("wave_height", 0.0, 3.0), ("wave_length", 0.3, 60.0), ("wave_speed", 0.0, 5.0),
                      ("choppiness", 0.0, 1.0), ("foam", 0.0, 1.0), ("reflection", 0.0, 1.0), ("roughness", 0.01, 1.0)):
        water[k] = float(water[k])
        if not (lo <= water[k] <= hi):
            raise SceneError(f"water.{k} must be in [{lo},{hi}]")
    water["center"] = [float(water["center"][0]), float(water["center"][1])]
    water["deep_color"] = _check_color(water["deep_color"], "water.deep_color")
    water["shallow_color"] = _check_color(water["shallow_color"], "water.shallow_color")
    water["foam_color"] = _check_color(water["foam_color"], "water.foam_color")
    scene["water"] = water

    scene["post"] = _deep_merge(DEFAULT_POST, data.get("post"))
    rd = _deep_merge(DEFAULT_RENDER, data.get("render"))
    rd["width"] = int(rd["width"]); rd["height"] = int(rd["height"])
    if not (64 <= rd["width"] <= MAX_RENDER_SIDE and 64 <= rd["height"] <= MAX_RENDER_SIDE):
        raise SceneError(f"render size must be in [64,{MAX_RENDER_SIDE}]")
    scene["render"] = rd
    scene["version"] = 1
    return scene


def new_scene(data: dict[str, Any]) -> dict[str, Any]:
    scene = validate_scene(data)
    scene["scene_id"] = "scene_" + secrets.token_hex(5)
    scene["created_at"] = time.time()
    return scene


# ------------------------------------------------------------------------ operations
def apply_operations(scene: dict[str, Any], operations: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply patch operations to a scene, returning a new validated scene."""
    if not isinstance(operations, list):
        raise SceneError("operations must be a list")
    s = copy.deepcopy(scene)
    for i, op in enumerate(operations):
        if not isinstance(op, dict):
            raise SceneError(f"operation {i} must be an object")
        kind = op.get("op")
        try:
            if kind == "add_object":
                s.setdefault("objects", []).append(copy.deepcopy(op["object"]))
            elif kind == "remove_object":
                before = len(s.get("objects", []))
                s["objects"] = [o for o in s.get("objects", []) if o.get("id") != op["id"]]
                if len(s["objects"]) == before:
                    raise SceneError(f"object {op['id']!r} not found")
            elif kind == "set_object":
                target = next((o for o in s.get("objects", []) if o.get("id") == op["id"]), None)
                if target is None:
                    raise SceneError(f"object {op['id']!r} not found")
                changes = op.get("changes") or {}
                if not isinstance(changes, dict):
                    raise SceneError("set_object.changes must be an object")
                for k in ("position", "rotation", "scale", "material", "type"):
                    if k in changes:
                        target[k] = copy.deepcopy(changes[k])
                if "params" in changes:
                    if not isinstance(changes["params"], dict):
                        raise SceneError("set_object.changes.params must be an object")
                    target.setdefault("params", {}).update(copy.deepcopy(changes["params"]))
            elif kind == "set_material":
                name = str(op["name"])
                s.setdefault("materials", {})[name] = {**s.get("materials", {}).get(name, {}), **(op.get("props") or {})}
            elif kind == "set_camera":
                s["camera"] = {**s.get("camera", {}), **(op.get("props") or {})}
            elif kind == "set_lighting":
                if "lights" in op:
                    s["lights"] = copy.deepcopy(op["lights"])
                if "environment" in op:
                    env = op["environment"]
                    if isinstance(env.get("sky"), dict):
                        base_sky = s.get("environment", {}).get("sky", {})
                        s.setdefault("environment", {})["sky"] = {**base_sky, **env["sky"]}
                    s["environment"] = {**s.get("environment", {}), **{k: v for k, v in env.items() if k != "sky"}}
            elif kind == "set_environment":
                env = op.get("props") or {}
                if isinstance(env.get("sky"), dict):
                    base_sky = s.get("environment", {}).get("sky", {})
                    s.setdefault("environment", {})["sky"] = {**base_sky, **env["sky"]}
                s["environment"] = {**s.get("environment", {}), **{k: v for k, v in env.items() if k != "sky"}}
            elif kind == "set_water":
                s["water"] = {**s.get("water", {}), **(op.get("props") or {})}
            elif kind == "set_post":
                s["post"] = {**s.get("post", {}), **(op.get("props") or {})}
            elif kind == "set_render":
                s["render"] = {**s.get("render", {}), **(op.get("props") or {})}
            elif kind == "set_name":
                s["name"] = str(op["name"])[:120]
            else:
                raise SceneError(f"unknown operation {kind!r}")
        except KeyError as exc:
            raise SceneError(f"operation {i} ({kind}) missing field {exc}") from exc
    validated = validate_scene(s)
    validated["scene_id"] = scene.get("scene_id")
    validated["created_at"] = scene.get("created_at")
    return validated


# ------------------------------------------------------------------------ scene store
class SceneStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        for p in self.root.glob("scene_*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("scene_id"):
                    self._cache[d["scene_id"]] = d
            except Exception:  # noqa: BLE001
                continue

    def _path(self, scene_id: str) -> Path:
        if not isinstance(scene_id, str) or not re.match(r"^scene_[0-9a-f]{10}$", scene_id):
            raise SceneError(f"invalid scene id {scene_id!r}")
        return self.root / f"{scene_id}.json"

    def save(self, scene: dict[str, Any]) -> None:
        sid = scene["scene_id"]
        with self._lock:
            self._cache[sid] = copy.deepcopy(scene)
            p = self._path(sid)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(scene, indent=1), encoding="utf-8")
            tmp.replace(p)

    def get(self, scene_id: str) -> dict[str, Any]:
        with self._lock:
            if scene_id in self._cache:
                return copy.deepcopy(self._cache[scene_id])
        p = self._path(scene_id)
        if not p.exists():
            raise SceneError(f"unknown scene id {scene_id!r}")
        d = json.loads(p.read_text(encoding="utf-8"))
        with self._lock:
            self._cache[scene_id] = d
        return copy.deepcopy(d)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"scene_id": s["scene_id"], "name": s.get("name", ""), "objects": len(s.get("objects", [])),
                     "updated": s.get("updated_at", s.get("created_at", 0))} for s in self._cache.values()]

    def delete(self, scene_id: str) -> bool:
        with self._lock:
            existed = scene_id in self._cache
            self._cache.pop(scene_id, None)
        p = self._path(scene_id)
        if p.exists():
            p.unlink()
            return True
        return existed
