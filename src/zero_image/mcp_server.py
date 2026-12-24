"""ZERO-IMAGE MCP server (official Python MCP SDK v2, ``MCPServer``, stdio transport).

Model-agnostic bridge between any MCP-compatible AI agent and the ZERO-IMAGE visual
construction engine.  The connected LLM reasons about the requested image and writes a
structured scene (JSON DSL) through these tools; ZERO-IMAGE builds the geometry, materials,
lighting, water, sky and renders actual raster pixels (no SVG, no external image API).
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image as MCPImage

from zero_image import __version__
from zero_image.api.scene_api import SceneAPI, dsl_reference
from zero_image.api.generation_api import GenerationAPI, field_reference

_api: SceneAPI | None = None
_api_lock = threading.Lock()


def get_api() -> SceneAPI:
    global _api
    with _api_lock:
        if _api is None:
            _api = SceneAPI()
        return _api


_gen_api = None
_gen_api_lock = threading.Lock()


def get_gen_api():
    """GenerationAPI for the text-to-image workflow (shares the same output directory as SceneAPI)."""
    global _gen_api
    with _gen_api_lock:
        if _gen_api is None:
            _gen_api = GenerationAPI()
        return _gen_api


mcp = MCPServer(
    name="zero-image",
    version=__version__,
    instructions=(
        "ZERO-IMAGE is a model-agnostic visual construction and 3D rendering engine. You (the connected AI agent) "
        "design the image: call get_scene_dsl_reference to learn the scene JSON DSL, build a persistent scene with "
        "build_scene (objects from parametric generators: box, sphere, cylinder, cone, torus, plane, disc, heightfield, "
        "lathe, loft, tube, extrude, custom mesh; materials with textures/roughness/metallic/emission/opacity; "
        "directional/point lights; procedural sky and clouds; displaced ocean water with reflections and foam), then "
        "render_scene to obtain a real raster PNG plus diagnostics. Inspect the image and the diagnostics, modify the "
        "scene (modify_scene / add_geometry / set_material / set_lighting / set_camera), render again, optionally "
        "refine_render and export_image. No external image generator is involved."
        " BLOB PAINTER (gradient descent, no photo): call get_canvas_reference, write a 2D canvas program with "
        "paint_canvas (or directly generate_blobs) and the engine learns your target from noise with thousands of "
        "Gaussian blobs (sparse Adam, coarse-to-fine, crops, densification) and returns the blob-painted PNG, a "
        "filmstrip and metrics."
    ),
)


def _j(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=str)


def _img_payload(payload: dict[str, Any]) -> list[Any]:
    path = payload.get("path")
    if path:
        try:
            return [_j(payload), MCPImage(path=path)]
        except Exception as exc:  # noqa: BLE001
            payload = {**payload, "image_attach_error": str(exc)}
    return [_j(payload)]


def _img_payload_multi(payload: dict[str, Any], paths: list[str | None]) -> list[Any]:
    out: list[Any] = [_j(payload)]
    for p in paths:
        if p:
            try:
                out.append(MCPImage(path=p))
            except Exception:  # noqa: BLE001
                continue
    return out


async def _bg(fn, *args, **kwargs):
    return await asyncio.to_thread(fn, *args, **kwargs)


def _err(exc: Exception) -> str:
    return _j({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- discovery
@mcp.tool(structured_output=False)
async def get_engine_status() -> str:
    """Return engine availability, capabilities, renderer features, hardware info and scene/render counts."""
    try:
        return _j(await _bg(get_api().get_engine_status))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_scene_dsl_reference() -> str:
    """Return the complete machine-readable reference of the scene DSL: camera, environment, lights, materials,
    all object generators and their parameters, water, post-processing, render settings and modify_scene operations.
    Call this first before building a scene."""
    return _j(dsl_reference())


# ------------------------------------------------------------------------------- scenes
@mcp.tool(structured_output=False)
async def build_scene(scene: dict[str, Any], name: str | None = None) -> str:
    """Create a persistent scene from a structured scene specification (JSON DSL). Returns a scene_id used by
    render_scene / modify_scene. `scene` follows get_scene_dsl_reference: keys name, camera, environment, lights,
    materials, objects, water, post, render."""
    try:
        return _j(await _bg(get_api().build_scene, scene, name))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_scene(scene_id: str) -> str:
    """Return the full JSON of a persistent scene (objects, materials, lights, camera, water, environment)."""
    try:
        return _j(await _bg(get_api().get_scene, scene_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def run_scene_program(code: str, name: str | None = None, render: bool = False,
                            width: int | None = None, height: int | None = None,
                            quality: str = "standard", time: float = 0.0) -> list[Any]:
    """Execute a sandboxed Python scene program written by you (the AI agent) and store the scene it builds.
    The program is pure computation: it may use Python syntax, the `math` module and safe builtins (no imports,
    no file/network/OS access, no dunder attributes) and must assign the scene specification dict to a variable
    named `scene` (same schema as build_scene / get_scene_dsl_reference). Loops and helper functions are allowed,
    so you can generate lofted hulls, lathe profiles, tubes, arrays of objects, etc. It runs in an isolated
    subprocess with a 10 s timeout. Returns the scene_id (+ printed output) and, when render=true, also renders
    the scene and returns the PNG image content with diagnostics."""
    try:
        res = await _bg(get_api().run_scene_program, code, name, render=render, width=width, height=height,
                        quality=quality, time=time)
        if render:
            return _img_payload(res)
        return [_j(res)]
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def list_scenes() -> str:
    """List persistent scenes with their scene_id, name, object count and update time."""
    try:
        return _j(await _bg(get_api().list_scenes))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def delete_scene(scene_id: str) -> str:
    """Delete a persistent scene."""
    try:
        return _j(await _bg(get_api().delete_scene, scene_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def modify_scene(scene_id: str, operations: list[dict[str, Any]]) -> str:
    """Modify a persistent scene with a list of operations: add_object, remove_object, set_object,
    set_material, set_camera, set_lighting, set_environment, set_water, set_post, set_render, set_name.
    See get_scene_dsl_reference -> modify_scene_operations."""
    try:
        return _j(await _bg(get_api().modify_scene, scene_id, operations))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def add_geometry(scene_id: str, obj: dict[str, Any]) -> str:
    """Add one geometric object to a scene. obj = {id, type, params, position, rotation, scale, material}
    (types and params: see get_scene_dsl_reference)."""
    try:
        return _j(await _bg(get_api().add_geometry, scene_id, obj))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def set_material(scene_id: str, name: str, props: dict[str, Any]) -> str:
    """Create or modify a material (albedo, roughness, metallic, texture, texture_scale, texture_tint, emission,
    emission_strength, opacity, bump). Assign it to objects with modify_scene set_object or in add_geometry."""
    try:
        return _j(await _bg(get_api().set_material, scene_id, name, props))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def set_lighting(scene_id: str, lights: list[dict[str, Any]] | None = None,
                       environment: dict[str, Any] | None = None) -> str:
    """Configure lighting. `lights`: list of directional/point lights (color, intensity, direction/position, shadows).
    `environment`: ambient, fog_density, fog_color, exposure, sky (zenith, horizon, ground, sun_color, sun_size,
    sun_glow, cloud_cover, cloud_color, cloud_dark, cloud_scale, cloud_seed)."""
    try:
        return _j(await _bg(get_api().set_lighting, scene_id, lights, environment))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def set_camera(scene_id: str, props: dict[str, Any]) -> str:
    """Set camera properties: position [x,y,z], target [x,y,z], up [x,y,z], fov (vertical degrees), near, far."""
    try:
        return _j(await _bg(get_api().set_camera, scene_id, props))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


# ------------------------------------------------------------------------------ renders
@mcp.tool(structured_output=False)
async def render_scene(scene_id: str, width: int | None = None, height: int | None = None,
                       quality: str = "standard", time: float = 0.0) -> list[Any]:
    """Render a persistent scene to a real raster PNG with the software 3D renderer. Returns the PNG image content
    plus JSON diagnostics: object visibility/coverage/bbox, luminance/contrast/edge statistics and warnings.
    quality: draft | standard | high. time: wave animation time in seconds."""
    try:
        res = await _bg(get_api().render_scene, scene_id, width=width, height=height, quality=quality, time=time)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def inspect_render(render_id: str) -> list[Any]:
    """Return a stored render (PNG image content) together with its diagnostics metadata for visual inspection."""
    try:
        res = await _bg(get_api().inspect_render, render_id)
        if not res.get("exists"):
            return [_j({"status": "error", "error": "render file is missing", **res})]
        return _img_payload({"status": "ok", **res})
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def refine_render(render_id: str, quality: str = "high", mode: str = "supersample") -> list[Any]:
    """Refine a stored render into a higher-quality image and return the new PNG + metrics.
    mode="supersample" (default): re-renders the persistent scene at 2x (quality="high") or 3x ("ultra")
    resolution and downsamples with Lanczos — real supersampled anti-aliasing of edges and textures.
    mode="splat": experimental differentiable Gaussian-splat optimisation (SparseAdam) of the image;
    quality then is fast | balanced | high | ultra. Returns a new render_id usable with export_image."""
    try:
        res = await _bg(get_api().refine_render, render_id, quality, mode)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def export_image(render_id: str, output_format: str = "png") -> str:
    """Export a stored render to PNG, JPEG or WebP and return its path."""
    try:
        return _j(await _bg(get_api().export_image, render_id, output_format))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def list_renders(scene_id: str | None = None, limit: int = 20) -> str:
    """List stored renders (optionally filtered by scene_id), newest first."""
    try:
        return _j(await _bg(get_api().list_renders, scene_id, limit))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_canvas_reference() -> str:
    """Return the complete machine-readable reference of the 2D canvas DSL used by paint_canvas / generate_blobs:
    background (solid/linear/radial), layers (ellipse, rect, polygon, line, noise, vignette, grain), blend modes,
    the sandbox rules and the recommended workflow (canvas program -> target -> gradient-descent blob painting)."""
    try:
        return _j(await _bg(get_api().get_canvas_reference))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def paint_canvas(code: str, name: str | None = None) -> list[Any]:
    """Execute a sandboxed 2D canvas program written by you (pure Python + math; it must assign a dict named
    `canvas`, see get_canvas_reference) and rasterise it into a target PNG. No photo is involved: the canvas is
    your visual instructions. Returns the target_id + PNG image. Feed that target_id to paint_blobs."""
    try:
        res = await _bg(get_api().run_canvas_program, code, name)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def paint_blobs(source_id: str, steps: int = 200, n_initial: int = 300, n_max: int = 2500,
                      seed: int = 7, max_seconds: float | None = None, quick: bool = False,
                      quality: str | None = None) -> list[Any]:
    """Gradient-descent blob painter: starting from random Gaussian blobs (noise), learn the target image
    (a target_id from paint_canvas or any render_id) with our differentiable rasteriser — sparse Adam,
    coarse-to-fine stages, random crops, error-driven densification. Returns JSON metrics (PSNR/SSIM vs target,
    blob count, loss curve, steps) + the blob-painted PNG + the filmstrip (step 0 noise -> final).
    quality preset: 'fast' (~5-10 s on CPU, 128 px, 80 steps, 200->900 blobs), 'balanced' (~25-35 s),
    'high' (~2 min, 176 px); or pass steps/n_initial/n_max explicitly."""
    try:
        res = await _bg(get_api().paint_blobs, source_id, steps=steps, n_initial=n_initial, n_max=n_max,
                        seed=seed, max_seconds=max_seconds, quick=quick, quality=quality)
        paths = [res.get("path")]
        if res.get("filmstrip"):
            paths.append(res["filmstrip"])
        payload = {**res, "filmstrip_path": res.get("filmstrip")}
        return _img_payload_multi(payload, paths)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def generate_blobs(code: str, steps: int = 200, n_initial: int = 300, n_max: int = 2500,
                         seed: int = 7, max_seconds: float | None = None, quick: bool = False,
                         name: str | None = None, quality: str | None = None) -> list[Any]:
    """One-call pipeline: your 2D canvas program (instructions) -> target raster -> gradient-descent blob
    painting from noise. Returns JSON + the blob-painted PNG + the filmstrip + the target PNG."""
    try:
        res = await _bg(get_api().generate_blobs, code, steps=steps, n_initial=n_initial, n_max=n_max,
                        seed=seed, max_seconds=max_seconds, quick=quick, name=name, quality=quality)
        paths = [res.get("path"), res.get("filmstrip"), res.get("target_path")]
        return _img_payload_multi(res, paths)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def list_paintings(limit: int = 20) -> str:
    """List stored blob paintings (newest first) with PSNR/SSIM, blob count and steps."""
    try:
        return _j(await _bg(get_api().list_paintings, limit))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_painting(painting_id: str) -> list[Any]:
    """Return a stored blob painting (PNG image) with its metrics, history and file paths."""
    try:
        res = await _bg(get_api().get_painting, painting_id)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def add_reference(url: str | None = None, path: str | None = None, data_base64: str | None = None,
                        role: str = "general", query: str = "", title: str = "", author: str = "unknown",
                        source: str = "llm-supplied", license: str = "unknown", license_url: str = "",
                        landing_url: str = "", tags: list[str] | None = None) -> str:
    """Register a visual reference YOU (the LLM) found with your own web-search/browsing tools.
    Provide exactly one of: url (ZERO-IMAGE downloads it), path (local file) or data_base64 (image bytes).
    Pass the provenance you found: author, source (site/provider), license, license_url, landing_url, and the
    role in the composition (subject, ocean, sky, texture, portrait, background...). Returns the ref_id."""
    try:
        return _j(await _bg(get_api().add_reference, url=url, path=path, data_base64=data_base64, role=role,
                            query=query, title=title, author=author, source=source, license=license,
                            license_url=license_url, landing_url=landing_url, tags=tags))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def search_references(query: str, role: str = "general", limit: int = 3, source: str = "openverse") -> str:
    """OPTIONAL fallback for LLMs without web search: search a CC-licensed API (openverse|wikimedia), download
    references and record provenance. Prefer add_reference with your own search results."""
    try:
        return _j(await _bg(get_api().search_references, query, role, limit, source))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def list_references() -> str:
    """List registered references with provenance (URL, author, source, licence, date, dimensions, role)."""
    try:
        return _j(await _bg(get_api().list_references))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_reference(ref_id: str) -> list[Any]:
    """Return a registered reference image with its provenance record."""
    try:
        res = await _bg(get_api().get_reference, ref_id)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def analyze_reference(ref_id: str) -> list[Any]:
    """Analyse a reference (classical CV): foreground mask (GrabCut), dominant colours, luminance/contrast,
    lighting direction hint, texture/edge/sharpness, horizon estimate, heuristic depth hint. Returns JSON + mask PNG."""
    try:
        res = await _bg(get_api().analyze_reference, ref_id)
        mask = (res.get("analysis") or {}).get("mask_path")
        return _img_payload_multi(res, [mask])
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def create_composition(composition: dict[str, Any], name: str | None = None) -> str:
    """Create a persistent layered composition (comp_<id>). Keys: name, width, height, background
    (solid|linear|radial|asset), layers [{id, asset_id (ref_id), role, mask: 'auto'|'none'|{'type':'rect','box':[...]},
    crop, position [cx,cy], scale, rotation, flip_x, opacity, blend: normal|multiply|screen|add|overlay|soft-light|
    multiband|seamless, feather, adjust {exposure,contrast,saturation,temperature}, z}], procedural [{type: water|
    haze|glow|shadow|reflection|vignette|grain|grade, ...}]. Each layer is independently editable; history is kept."""
    try:
        return _j(await _bg(get_api().create_composition, composition, name))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_composition(composition_id: str) -> str:
    """Return the full JSON of a composition (layers, procedural steps, history)."""
    try:
        return _j(await _bg(get_api().get_composition, composition_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def list_compositions() -> str:
    """List stored compositions."""
    try:
        return _j(await _bg(get_api().list_compositions))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def modify_composition(composition_id: str, operations: list[dict[str, Any]]) -> str:
    """Patch a composition without rebuilding it. Ops: add_layer, remove_layer, set_layer (id, changes),
    reorder_layers (order), set_background, add_procedural, set_procedural (index, step), remove_procedural (index),
    set_canvas, set_name. History preserved."""
    try:
        return _j(await _bg(get_api().modify_composition, composition_id, operations))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def render_composition(composition_id: str, width: int | None = None, height: int | None = None) -> list[Any]:
    """Render a composition to a raster target PNG (masked reference layers, transforms, Poisson seamless cloning,
    Laplacian-pyramid blending, colour transfer, procedural water/haze/reflections). Returns JSON + target image +
    diagnostics; pass the returned target_id to paint_blobs / evaluate_composition."""
    try:
        res = await _bg(get_api().render_composition, composition_id, width, height)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def evaluate_composition(target_id: str) -> str:
    """Stage-B heuristic evaluation of a rendered composition target (contrast, edge density, colourfulness,
    coverage), independent from stage-A reference quality and stage-C Gaussian fidelity (PSNR/SSIM)."""
    try:
        return _j(await _bg(get_api().evaluate_composition, target_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def get_generation_status(job_id: str) -> str:
    """Return the status of a render id (completed + diagnostics) or a background job."""
    try:
        return _j(await _bg(get_api().get_generation_status, job_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def cancel_generation(job_id: str) -> str:
    """Cancel a queued/running background job (scene renders are synchronous and complete immediately)."""
    try:
        return _j(await _bg(get_api().cancel_generation, job_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


# ============================================================================= text-to-image generation (v0.6)
@mcp.tool(structured_output=False)
async def get_visual_program_guide() -> str:
    """READ THIS FIRST for text-to-image. Reference for the continuous-field 2D scene DSL used by
    generate_image(scene=...|program=...): background types, materials (albedo/roughness/metallic/height/bevel/
    noise/emission), shape types (ellipse, box, capsule, polygon, plane, noise), lights (directional/point/ambient),
    post (exposure, bloom, vignette, grain, dof, fog), and a complete example. Also documents the sandbox
    program API (pure Python + math, assign `scene`)."""
    try:
        return _j(field_reference())
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def generate_image(prompt: str, width: int = 576, height: int = 384, quality: str = "standard",
                         seed: int = 0, scene: dict[str, Any] | None = None,
                         program: str | None = None,
                         portrait: dict[str, Any] | None = None) -> list[Any]:
    """Create an ORIGINAL image from a text prompt (no reference photo, no image search, no compositing).

    The connected LLM is the visual brain: read get_visual_program_guide, author the visual representation
    (a continuous-field 2D scene dict via `scene`, or a sandboxed Python program via `program` that assigns
    `scene`), and pass it here.  The engine builds the 2D signed-distance fields, lights them (diffuse + GGX
    specular + rim, cast shadows, ambient occlusion, micro-noise), tone-maps and returns a real PNG plus
    diagnostics (luminance, edge density, an ASCII preview for non-visual models) and a generation_id you can
    refine with refine_image(generation_id, scene=...|program=...).  If neither scene nor program is given, a
    deterministic keyword compiler builds a heuristic scene (quality_path="heuristic") — always pass your own
    program for real semantic control.
    quality: draft (fast), standard (2x supersampling), high (3x).
    PORTRAIT: pass portrait={...} to use the procedural human-head construction system (anatomical
    parameters: hairstyle short|medium|long|bun|bald|curly, gender female|male|neutral, skin fair|light|olive|
    tan|brown|dark, hair black|brown|blonde|red|grey|white|blue|pink, eyes brown|blue|green|hazel|grey|amber,
    lighting studio|sunset|night|dramatic, beard, glasses, age, yaw, tilt, size, cx, cy).  It builds ~180 lit
    shapes (skull, brow ridge, eye sockets, eyeballs+iris+pupil+catchlight, lids, lashes, 16 eyebrow strands,
    nose bridge/tip/alae/nostrils, lips, cheekbones, jaw, ears, neck, hair masses + strands) for a detailed face.
    Returns JSON + PNG image."""
    try:
        res = await _bg(get_gen_api().generate_image, prompt, width=width, height=height, quality=quality,
                        seed=seed, scene=scene, program=program, portrait=portrait)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def refine_image(generation_id: str, scene: dict[str, Any] | None = None,
                       program: str | None = None, portrait: dict[str, Any] | None = None,
                       width: int | None = None, height: int | None = None,
                       quality: str | None = None, seed: int | None = None) -> list[Any]:
    """Modify the visual program/scene of an existing generation and render a new revision (history kept).
    Returns JSON + the new PNG.  Use it in the inspect → modify → render loop instead of starting over."""
    try:
        res = await _bg(get_gen_api().refine_image, generation_id, scene=scene, program=program,
                        portrait=portrait, width=width, height=height, quality=quality, seed=seed)
        return _img_payload(res)
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@mcp.tool(structured_output=False)
async def get_generation(generation_id: str) -> str:
    """Return a stored generation (prompt, revision, diagnostics, ASCII preview, history, path)."""
    try:
        return _j(await _bg(get_gen_api().get_generation, generation_id))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def list_generations(limit: int = 20) -> str:
    """List stored text-to-image generations (newest first)."""
    try:
        return _j(await _bg(get_gen_api().list_generations, limit))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool(structured_output=False)
async def export_generation(generation_id: str, output_format: str = "png") -> str:
    """Export the current revision of a generation as png, jpg or webp."""
    try:
        return _j(await _bg(get_gen_api().export_generation, generation_id, output_format))
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
