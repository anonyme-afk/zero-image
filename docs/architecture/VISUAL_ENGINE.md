# ZERO-IMAGE visual construction engine — architecture

Version 0.3.0. This document describes the primary engine: LLM-directed visual construction
(scene DSL + sandboxed scene programs) and the CPU software renderer. The earlier Gaussian-Latent
Diffusion stack is preserved as experimental code (see the end of this document).

## 1. Division of responsibility

| Layer | Responsibility |
|---|---|
| External LLM (any provider, via any MCP host) | Understands the request, plans composition, designs geometry/materials/lighting, writes the scene (JSON DSL or Python scene program), inspects the PNG + diagnostics, requests modifications. |
| MCP server (`zero_image.mcp_server`) | Standard tool discovery, validated arguments, JSON text + `image/png` content responses, persistent scene ids, meaningful errors. No provider-specific logic. |
| `SceneAPI` | Persists scenes (`<output_dir>/scenes/scene_<10hex>.json`), stores renders (`<output_dir>/renders/render_<id>.png` + `index.json`), exposes status, export and refinement. |
| `visual/` | Scene validation, mesh generation, G-buffer rasterisation, shadow maps, planar reflection, shading, procedural sky, ocean, post-processing, diagnostics, sandboxed program execution. |

## 2. Scene DSL

A scene is a plain JSON document validated by `visual/scene.py::validate_scene`:

```
{ "name", "camera": {position, target, up, fov, near, far},
  "environment": {sky: {zenith, horizon, ground, sun_color, sun_size, sun_glow,
                        cloud_cover, cloud_color, cloud_dark, cloud_scale, cloud_seed},
                  ambient, fog_density, fog_color, exposure},
  "lights": [ {type: directional|point, direction|position, color, intensity, shadows} ],
  "materials": {name: {albedo, roughness, metallic, texture, texture_scale, texture_tint,
                       emission, emission_strength, opacity, bump, ior}},
  "objects": [ {id, type, params, position, rotation, scale, material} ],
  "water": {enabled, level, center, size, resolution, wave_height, wave_length, wave_speed,
            choppiness, deep_color, shallow_color, foam, foam_color, reflection, roughness, seed},
  "post": {bloom, bloom_threshold, vignette, grain, saturation, contrast, sharpen},
  "render": {width, height} }
```

* Defaults are deep-merged for every section.
* Limits: ≤ 600 objects, 1–12 lights, render sides 64–1536 px, water resolution ≤ 220², ids match
  `[A-Za-z0-9_-]{1,64}`, finite numbers only. Invalid input raises `SceneError` with a precise
  message (never silently ignored).
* `apply_operations(scene, ops)` implements the patch operations used by `modify_scene`
  (`add_object`, `remove_object`, `set_object`, `set_material`, `set_camera`, `set_lighting`,
  `set_environment`, `set_water`, `set_post`, `set_render`, `set_name`) and re-validates.

## 3. Geometry (`visual/meshgen.py`)

All generators return `Mesh(vertices, faces, normals, uvs)`; world placement uses
`model_matrix(position, rotation, scale)` and inverse-transpose normal transforms.

| Generator | Parameters | Typical use |
|---|---|---|
| `box` | size, center | walls, cabins, crates |
| `sphere` / `ellipsoid` | radius or radii, segments, rings | balls, buoys, piles, foliage blobs |
| `cylinder` / `cone` | radius(_top), height, segments, caps | masts, posts, drums, stacks |
| `torus` | major_radius, minor_radius, segments, rings | life rings, tyres, pipes |
| `plane` / `disc` | width, depth, nx, nz / radius, segments | ground, floors |
| `heightfield` | width, depth, nx, nz, heights (2D array) | terrain, dunes, relief |
| `lathe` | profile [[r,y],…], segments, closed | barrels, bottles, vases, bowls |
| `loft` | sections [[[x,y,z],…],…], closed, cap_start/end | hulls, fuselages, canopies |
| `tube` | points, radius (or radii), segments, closed | ropes, rails, rods, cables, rigging |
| `extrude` | polygon [[x,y],…], depth | plates, beams, letters, brackets |
| `mesh` | vertices, faces, uvs, smooth | fully custom geometry |

## 4. Renderer (`visual/renderer.py`)

Pipeline (`render_scene(scene, width, height, time_s, shadow_size)`):

1. **Geometry build** — every object is generated and transformed into world space.
   When `water.enabled`, a grid mesh is displaced by `wave_height(x, z, t)` (sum of 5 directional
   wave trains with dispersion `ω = 0.5·√(9.8k)`).
2. **G-buffer pass** (`rasterize_gbuffer`) — per-triangle:
   * near-plane clipping in **camera space** (Sutherland–Hodgman, interpolating world position,
     normal and uv), then perspective projection;
   * pixel-bbox barycentric rasterisation with perspective-correct interpolation
     (`b_i = (w_i/z_i)·z`) into: depth, world position (3), normal (3), uv (2), material id,
     object id (water = 0, sky = −1).
3. **Shadow map** (`rasterize_shadowmap`) — orthographic depth map from the first shadowed
   directional light; `_shadow_factor` does 3×3 PCF with a bias.
4. **Surface shading** (`_shade_surfaces`) — per material: procedural texture albedo, roughness,
   metallic, emission, opacity, bump perturbation; hemispheric ambient (sky zenith/horizon vs
   ground); per light: Lambert diffuse + Blinn–Phong-like normalised specular with Schlick Fresnel
   and GGX-style exponent `2/α²−2`; distance fog; opacity blend against the sky behind.
   Empty pixels receive the procedural sky (`_sky_color`): zenith→horizon gradient, ground
   hemisphere, sun disc + glow + halo, fBm clouds with sun-facing lighting.
5. **Planar water reflection** — when water is enabled and `reflection > 0.01`, the geometry
   (without water) is mirrored about `y = water.level` and rendered at half resolution; the
   mirrored sky rays are reflected accordingly. `_shade_water` shades water pixels: analytic wave
   normals, Fresnel (`F0 = 0.02`), distorted reflection lookup (distance-scaled by wave normal),
   body colour from deep/shallow mix by wave height, sun glints (normalised specular), foam on
   crests and steep slopes, fog.
6. **Post-processing** (`_post_process`) — exposure, bloom (threshold + two-radius blur), ACES
   filmic tonemap, sRGB transfer, saturation, contrast, unsharp mask, vignette, deterministic grain.
7. **Diagnostics** (`_diagnostics`) — mean/std luminance, edge density, saturation, clipped
   highlights fraction, background/water fractions, per-object visible pixels, coverage, bbox,
   mean depth and mean luminance, plus warnings (object not visible, no geometry visible, very low
   contrast, too dark/bright, flat image, clipped highlights). These let a model without vision
   make structured corrections and prevent false claims of visual inspection.
8. **Output** — 8-bit RGB PNG via Pillow.

### Performance notes (dev CPU: Pentium N6000, 2 cores / 4 threads, no AVX)

| Scene | Resolution | Triangles | Time |
|---|---|---|---|
| smoke (plane + sphere + box) | 480×270 | 1 230 | 1.1–2.3 s |
| fishing boat, ocean 120×120, 61 objects | 640×360 | 33 780 | ~9–12 s |
| fishing boat | 768×432 | 33 780 | ~11–13 s |
| `refine_render(high)` on 768×432 (2× SSAA → 1536×864) | — | — | ~50 s |

The water grid (28 800 triangles at 120×120) dominates G-buffer time; the shadow-map loop is pure
Python over triangles (0.6 s for 33 k triangles at 768²).

## 5. Sandboxed scene programs (`visual/program.py`)

`run_scene_program(code, name=None, render=False, …)`:

* **Static checks** (AST): forbidden node types (`Import`, `ImportFrom`, `Global`, `Nonlocal`,
  `ClassDef`, `Async*`, `Await`, `With`, `Yield*`, `Delete`); forbidden names (`open`, `eval`,
  `exec`, `compile`, `__import__`, `input`, `getattr`, `setattr`, `delattr`, `globals`, `locals`,
  `vars`, `dir`, `type`, `object`, `super`, `memoryview`, `bytearray`, `classmethod`,
  `staticmethod`, `property`, …); no names or attributes starting with `_`; no bytes literals;
  ≤ 40 000 AST nodes, ≤ 200 000 characters.
* **Restricted namespace**: whitelisted builtins (`abs`, `all`, `any`, `bool`, `dict`,
  `enumerate`, `filter`, `float`, `int`, `len`, `list`, `map`, `max`, `min`, `pow`, `range`,
  `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`, exceptions, a capturing `print`) plus the
  `math` module. No other modules, no file objects, no frames.
* **Isolated execution**: the program runs in a child process (`sys.executable -c runner`, code on
  stdin, result JSON on stdout) with a hard timeout (default 10 s; the child is killed on
  timeout). If a subprocess cannot be started, restricted in-process execution is used as fallback.
* **Output**: the program must assign a `dict` to `scene`; the result is converted to plain JSON
  types (non-finite numbers, non-string keys and exotic objects are rejected), then validated and
  persisted exactly like `build_scene`.

Threat model: the sandbox is intended for *cooperative-but-buggy* LLM code and for blocking
obvious exfiltration attempts (imports, file I/O, frame walking, attribute traversal). It is not a
formally verified capability sandbox; run untrusted third-party code at your own risk.

## 6. Refinement

* `refine_render(render_id, quality="high", mode="supersample")` re-renders the persistent scene
  at 2× (`high`) or 3× (`ultra`) resolution (capped at 1536 px) and downsamples with Lanczos →
  genuine supersampled anti-aliasing; returns PSNR vs original, edge densities and timings.
* `mode="splat"` runs the preserved differentiable Gaussian-splat optimiser (SparseAdam,
  coarse-to-fine, densification). On coarse images it works well; on sharp renders it flattens
  detail unless given a large splat budget — documented as experimental.

## 7. Preserved experimental stack (Gaussian-Latent Diffusion)

`engine/`, `optimization/`, `generation/`, `training/` and `experiments/ae/` contain the v0.2
pipeline: clean-room differentiable Gaussian rasteriser, Gaussian-splat autoencoder, text encoder,
latent DiT, DDPM/DDIM, Mode A reconstruction and splat refinement. It is not imported by the
visual engine and is not required to run ZERO-IMAGE. See `docs/research/adr/ADR-005-gaussian-latent-diffusion.md`
and `docs/benchmarks/BENCHMARKS.md` for the measured results (undertrained on CPU; abstract outputs).
