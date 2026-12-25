# ZERO-IMAGE

**A model-agnostic visual engine controlled by any LLM through MCP: gradient-descent Gaussian blob painter + 3D construction renderer.**

> The connected LLM is the creative brain. ZERO-IMAGE is the visual engine. MCP is the bridge.

## Primary path — gradient-descent blob painter (no photo goes in)

You (the LLM) write **visual instructions** as a small sandboxed Python *2D canvas program*; ZERO-IMAGE
rasterises them into a target image, then **tens of thousands of soft Gaussian colour blobs start from
noise and learn that target by gradient descent** — the method of
[`sirioberati/gradient-descent-for-a-face`](https://github.com/sirioberati/gradient-descent-for-a-face)
(clean-room re-implementation: sparse Adam, coarse-to-fine stages, random crops, error-driven
densification, snapshots). The output PNG is literally blobs of colour painted by code.

```
LLM canvas program (instructions, sandboxed Python)   ←  no photo, no diffusion model, no external API
        │  paint_canvas / generate_blobs
        ▼
canvas.py → target raster (target_<id>.png)
        │  paint_blobs
        ▼
gradient-descent blob painter: 300 → 3 000 blobs from noise, 240 steps
        ▼
blob painting PNG + filmstrip (step 0 noise → final) + compare sheet + PSNR/SSIM/loss metrics
```

Measured through the real MCP server (`python scripts/run_blob_paint_tests.py`):

| Canvas program (LLM instructions) | Target | Steps | Blobs | Time (CPU) | PSNR | SSIM |
|---|---|---|---|---|---|---|
| `examples/canvas_programs/apple_2d.py` | 160×160 | 240 | 300 → 3 000 | 101.6 s | 30.24 dB | 0.855 |
| `examples/canvas_programs/sunset_mountains.py` | 192×128 | 220 | 300 → 2 800 | 87.4 s | 28.07 dB | 0.887 |
| `examples/canvas_programs/portrait_face.py` | 176×220 | 240 | 300 → 3 200 | 116.0 s | 29.46 dB | 0.894 |

Images: `assets/examples/blob_apple_{target,painting,filmstrip}.png`, `blob_sunset_*`, `blob_face_*`.Details:
[`docs/architecture/BLOB_PAINTER.md`](docs/architecture/BLOB_PAINTER.md), ADR-007.

> Licence note: the upstream repository declares **no licence**; it is cloned unmodified under
> `research/upstream/` (git-ignored) for study only and **no upstream code was copied**.

---

## Text-to-image path (v0.6.x) — continuous-field 2D renderer + camera pass

`generate_image(prompt, width, height, quality, seed, scene=..., program=..., portrait=...)` turns a
prompt into an **original PNG** with no reference photo, no image search, no trained model, CPU only.
The connected LLM is the visual brain: it authors a *continuous-field 2D scene* — signed-distance
shapes raised into reliefs and lit like surfaces — or a sandboxed Python program (with the `fl`
building-block library) or anatomical portrait parameters.

```
prompt → LLM authors scene / program / portrait
       → field2d: SDF shapes → bevel height → normals → lights (Lambert + GGX, rim, cast shadow, AO)
       → micro-noise, quilted textures (Efros-Freeman), multi-scale fiber strands (fur/hair/grass)
       → camera pass: ACES filmic tonemap, shadow fill, micro-contrast, chromatic aberration,
         lens flare, cos⁴ optical vignette, sensor grain
       → PNG + diagnostics (luminance, edge density, ASCII preview) + generation_id
refine_image(generation_id, ...) → new revision, history kept
```

- **Scene DSL** (`get_visual_program_guide`): shapes `ellipse | box | capsule | polygon | plane | noise`;
  materials with `albedo, roughness, metallic, height, bevel, emission, noise, fiber*, tex*`; lights
  `directional | point | ambient`; `post.camera`; `render.aa`.
- **Textures** (`visual/quilting.py`): 10 procedural tiles (wood, marble, fabric, ripple, stone, bark,
  sand, cloud, leaf, water) quilted with Efros-Freeman min-cut boundaries — training-free.
- **Fibers** (`visual/photo.py:fiber_layer`): two vectorised passes per shape (long undercoat + short
  guard hairs), flow field radial/down/up/angle, Kajiya-Kay-like sheen along the key light.
- **Camera pass** (`visual/photo.py:apply_camera_pass`): A/B measured shadow floor p05 +61 % on a storm
  castle scene (`docs/benchmarks/ab_camera_pass_v061.md`).
- **Portrait anatomy** (`paint/anatomy.py:head_scene`): ~180 lit shapes — skull, brow ridge, sockets,
  eyes with iris/pupil/catchlights, lids, lashes, eyebrow strands, nose, lips, cheekbones, jaw, ears,
  neck, hair masses + strands, beard, glasses, age lines, 4 lighting moods.
- **Benchmarks (honest)**: `docs/benchmarks/generation_benchmark_v061.md` (heuristic floor — 6/10 prompts
  not recognisable) and `docs/benchmarks/generation_benchmark_llm_v061.md` (10/10 rendered from
  LLM-authored programs: 7–187 shapes, edge density 0.085–0.221, 2.4–8.0 s draft 384×384).

Honest limit: the result is a shaded 2D relief illustration with photographic finishing — not a
diffusion-grade photograph. Quality equals the scene the LLM writes, plus the engine's finish layers.

## Retrieval-guided synthesis (v0.5.0) — real references → fusion → blobs

The LLM **searches the web itself** (any model with browsing tools) and passes the reference photos it
found through `add_reference(url|path|data_base64, role, author, source, license, license_url,
landing_url)`. ZERO-IMAGE records full provenance, analyses each reference with classical CV
(`analyze_reference`: GrabCut mask, dominant colours, lighting hint, texture, horizon, depth hint),
builds an editable layered composition (`create_composition` / `modify_composition`, history kept),
renders a **raster target** with real fusion (`render_composition`: masks, transforms, alpha/blend
modes, Laplacian-pyramid multiband blending, Poisson seamless cloning, Reinhard colour transfer,
procedural haze/glow/shadows/reflections/water/vignette/grain), then the Gaussian blob painter learns
that target (`paint_blobs`, speed presets `fast` ≈7–13 s / `balanced` ≈18–50 s / `high` ≈2 min).

Measured through MCP with real CC BY 2.0 references (reports with attribution in
`docs/benchmarks/reference_test_{boat,portrait}_report.json`; images in `outputs/reference_tests/`):

| Experiment | References | Target render | B composition | Blob fast | Blob balanced |
|---|---|---|---|---|---|
| Fishing boat at sunset | 4 (boat, ocean, sunset sky, wood planks) | 384×216, 1.0 s | std 0.178, edge 0.0525, colourfulness 0.188 | 13.4 s, 900 blobs, PSNR 21.6 / SSIM 0.61 | 47.5 s, 1 500 blobs, PSNR 27.0 / SSIM 0.88 |
| Portrait | 1 (B&W smiling portrait) | 320×400, 0.6 s | std 0.230, edge 0.0384, colourfulness 0.038 | 16.8 s, 900 blobs, PSNR 22.2 / SSIM 0.72 | 51.5 s, 1 500 blobs, PSNR 30.4 / SSIM 0.94 |
| Dolphin in a living room | 2 (dolphin, living room) | 384×288, 0.58 s | std 0.219, edge 0.0439, colourfulness 0.122 | 7.4 s, 900 blobs, PSNR 21.0 / SSIM 0.66 | 13.8 s, 1 500 blobs, PSNR 27.1 / SSIM 0.90 (high 129 s, 3 200 blobs, PSNR 27.7 / SSIM 0.90) |
| Populated house block | 3 (row of houses, two crowd photos) | 384×256, 0.58 s | std 0.265, edge 0.112, colourfulness 0.191 | 6.0 s, 900 blobs, PSNR 17.5 / SSIM 0.48 | 14.1 s, 1 500 blobs, PSNR 21.5 / SSIM 0.76 (high 95 s, 3 200 blobs, PSNR 21.7 / SSIM 0.76) |

Images of the last two (the reference photos themselves stay in the git-ignored `outputs/`):
`assets/examples/dolphin_house_01_target.png`, `dolphin_house_02_blob_high.png`,
`house_block_01_target.png`, `house_block_02_blob_high.png`.
Replay: `python scripts/run_reference_dolphin_test.py`, `python scripts/run_reference_block_test.py`.

Evaluation is kept separate: **A** reference quality, **B** composition quality (heuristics),
**C** Gaussian fidelity (PSNR/SSIM measure reproduction of the target only). Details:
[`docs/architecture/RETRIEVAL_SYNTHESIS.md`](docs/architecture/RETRIEVAL_SYNTHESIS.md), ADR-008.
Downloaded third-party photographs stay in the local git-ignored output folder, never in the repo.
Replay: `python scripts/run_reference_boat_test.py` and `python scripts/run_reference_portrait_test.py`.

---

## Second path — 3D visual construction engine

You (an AI agent) receive a natural-language request, reason about the image, design the scene,
and send it to ZERO-IMAGE through the Model Context Protocol — as a declarative **scene JSON DSL**
or as a **sandboxed Python scene program** you write yourself. ZERO-IMAGE builds the meshes,
materials, procedural textures, lights, procedural sky/clouds and a displaced ocean, rasterises a
z-buffered G-buffer in numpy, and returns a **real raster PNG** plus measurable diagnostics.
Inspect it, modify the persistent scene, render again, refine and export. Any `render_id` can
also be fed to `paint_blobs` to repaint it as gradient-descent blobs.

No external image-generation API. No pretrained image-generation weights. No SVG, no CSS, no
hard-coded demonstration image. Every pixel is computed in this repository.

---

## What it can do

* **General-purpose geometry** — parametric generators: `box`, `sphere`, `ellipsoid`, `cylinder`,
  `cone`, `torus`, `plane`, `disc`, `heightfield`, `lathe` (revolved profiles), `loft` (skinned
  rings → hulls, fuselages), `tube` (ropes, rails, rods, cables), `extrude` (ear-clipped polygons),
  custom `mesh` (vertices/faces). Objects can be positioned, rotated (Euler XYZ), scaled, and
  combined freely (up to 600 objects per scene).
* **Materials & procedural textures** — albedo, roughness, metallic, emission, opacity, bump, tint,
  and procedural textures (`wood`, `planks`, `brick`, `stone`, `metal`, `rust`, `fabric`, `rope`,
  `terrain`, `noise`) evaluated in world/UV space.
* **Lighting & atmosphere** — directional lights (with shadow maps + PCF), point lights,
  hemispheric ambient, fog, procedural sky gradient with sun disc, glow, halo and fBm clouds,
  exposure control.
* **Ocean** — 3D wave-displaced water surface, analytic wave normals, Fresnel, planar mirror
  reflection pass (re-rendered scene), sun glitter, foam on crests/steep slopes, atmospheric fog.
* **Post-processing** — bloom, ACES filmic tonemapping, sRGB, saturation, contrast, unsharp mask,
  vignette, grain.
* **Iterative loop** — persistent `scene_id`s; `render_scene` returns the PNG + diagnostics
  (per-object visibility, coverage, bbox, mean depth/luminance, warnings) so even a model without
  vision can make structured corrections; `modify_scene` / `add_geometry` / `set_material` /
  `set_lighting` / `set_camera` patch the scene; `refine_render` performs supersampled
  anti-aliasing (2×/3× re-render + Lanczos) or experimental Gaussian-splat optimisation.
* **Sandboxed scene programs** — `run_scene_program` executes LLM-written Python (safe builtins +
  `math` only, no imports / I/O / dunder access) in an isolated subprocess with a 10 s timeout;
  the program assigns a `scene` dict (loops and helper functions allowed) and can render directly.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[mcp,dev]"
pytest -q                                           # full suite
python scripts/run_blob_paint_tests.py             # LLM canvas → target → blob painting via MCP (~3 min CPU)
```

Run the MCP server (stdio):

```bash
zero-image-mcp                                      # or: python zero_image_mcp/server/zero_image_mcp.py
```

Register it in any MCP-compatible host (Claude Desktop, Claude Code, GPT/DeepSeek/Qwen agents,
…) — see `zero_image_mcp/configuration/` for ready-made snippets:

```json
{
  "mcpServers": {
    "zero-image": {
      "command": "python",
      "args": ["-m", "zero_image.mcp_server"],
      "env": { "ZERO_IMAGE_OUTPUT_DIR": "/abs/path/ZERO-IMAGE/outputs" }
    }
  }
}
```

### MCP tools

| Tool | Purpose |
|---|---|
| `get_canvas_reference` | reference of the 2D canvas DSL (backgrounds, layers, blends, sandbox, workflow) |
| `paint_canvas` | execute a sandboxed LLM canvas program → target PNG (`target_id`) |
| `paint_blobs` | gradient-descent blob painting of a target or render → PNG + filmstrip + PSNR/SSIM/loss |
| `generate_blobs` | one call: canvas program → target → blob painting (JSON + painting + filmstrip + target) |
| `list_paintings` / `get_painting` | blob painting history and retrieval |
| `add_reference` | register a reference YOU found (url / path / base64) with provenance |
| `search_references` | optional fallback search (Openverse / Wikimedia) for LLMs without web search |
| `list_references` / `get_reference` | reference library + provenance |
| `analyze_reference` | classical-CV analysis (GrabCut mask, colours, lighting, texture, horizon, depth hint) |
| `create_composition` / `modify_composition` / `get_composition` / `list_compositions` | persistent layered composition (layers, transforms, masks, blends, adjust, procedural steps, history) |
| `render_composition` | fuse the composition into a raster target (Poisson, Laplacian pyramids, colour transfer, procedural completion) |
| `evaluate_composition` | stage-B heuristic metrics of a target (separate from PSNR/SSIM fidelity) |
| `get_engine_status` | capabilities, renderer features, scenes/renders counts |
| `get_scene_dsl_reference` | machine-readable reference of the whole scene DSL (generators, materials, lights, water, post, operations) |
| `build_scene` | create a persistent scene from a scene JSON |
| `run_scene_program` | execute a sandboxed LLM-written Python scene program → persistent scene (+ optional render) |
| `get_scene` / `list_scenes` / `delete_scene` | inspect / manage persistent scenes |
| `modify_scene` | apply patch operations (`add_object`, `remove_object`, `set_object`, `set_material`, `set_camera`, `set_lighting`, `set_environment`, `set_water`, `set_post`, `set_render`) |
| `add_geometry` / `set_material` / `set_lighting` / `set_camera` | focused scene edits |
| `render_scene` | render to PNG (quality `draft`/`standard`/`high`, up to 1536 px) and return image content + diagnostics |
| `inspect_render` | return a stored render image + diagnostics |
| `refine_render` | supersampled anti-aliasing (default) or experimental splat optimisation |
| `export_image` | export to PNG / JPEG / WebP |
| `list_renders` / `get_generation_status` / `cancel_generation` | render history, status, job control |

Tools return standard MCP content: a JSON text block plus an `image/png` content block.

### Example: a scene program (LLM-authored)

`examples/scene_programs/fishing_boat_sunset.py` builds a complete wooden fishing boat (lofted
hull from 18 sections, deck, gunwales, stem post, railings, wheelhouse with windows/door/roof
rack/exhaust/antenna, mast, boom, rigging, crates, barrels, winch, net pile, life ring, fenders,
three fishing rods with lines into the water), a displaced ocean with foam and reflections, a
sunset sky with clouds and sun, warm key light + cool fill + cabin lamp.

```python
# executed by the engine in a sandbox (math + safe builtins only)
sections = []
for i in range(18):
    ...
scene = {"name": "wooden fishing boat on rough seas at sunset", "camera": {...},
         "materials": {...}, "objects": [...], "water": {"enabled": True, ...}, ...}
```

```python
from zero_image.api.scene_api import SceneAPI
api = SceneAPI(output_dir="outputs")
res = api.run_scene_program(open("examples/scene_programs/fishing_boat_sunset.py").read(),
                            render=True, width=768, height=432)
print(res["path"], res["diagnostics"]["mean_luminance"])
```

A second, unrelated example — `examples/scene_programs/castle_on_hill.py` (heightfield hill,
stone keep, curtain walls with battlements, four towers with conical roofs, gate, windows, flag,
trees, rocks, reflective lake, cloudy dusk sky) — shows the same engine builds any subject:

```python
api.run_scene_program(open("examples/scene_programs/castle_on_hill.py").read(), render=True)
# → assets/examples/castle_on_hill_sunset.png
```

Final generation tests (both driven through the real MCP server):

```bash
python scripts/run_generation_tests.py
# test #1  apple            -> assets/examples/final_test_apple.png          (768x768, 2x SSAA)
# test #2  readable text    -> assets/examples/final_test_quote_text.png     (1280x640, 2x SSAA)
```

* `examples/scene_programs/apple.py` — parametric apple mesh (profile tables + 5 lobes + dimples),
  tapered curved stem, veined leaf, wooden table, studio lights.
* `examples/scene_programs/quote_text.py` — "UNE IMAGE / VAUT MILLE MOTS" drawn with a hand-built
  stick typeface: every stroke is an exact flat quad, emissive amber/paper materials, dark sky.

End-to-end acceptance through the real MCP server (stdio client → tools → PNG):

```bash
python scripts/run_boat_acceptance.py          # ~77 s on the dev CPU
python scripts/minimal_mcp_client.py           # second, SDK-free raw JSON-RPC client
```

It runs `run_scene_program(render=True)` → `inspect_render` → `modify_scene` (water/lighting/post)
→ `render_scene` → `refine_render(high)` (2× SSAA) → `export_image` and writes
`outputs/acceptance/fishing_boat/` (`01_first_render.png`, `02_refined_render.png`,
`03_refined_aa.png`, `comparison_sheet.png`, `report.json`).

---

## Architecture

```
        ┌────────────────────────── external LLM (any provider) ──────────────────────────┐
        │  understands the request · plans composition · writes scene JSON or a Python     │
        │  scene program · inspects PNG + diagnostics · sends modifications              │
        └───────────────────────────────────┬──────────────────────────────────────────────┘
                                            │  MCP (stdio, official Python SDK v2)
        ┌───────────────────────────────────▼──────────────────────────────────────────────┐
        │  zero_image.mcp_server  →  SceneAPI  →  SceneStore (persistent scene_<id>.json)  │
        └───────────────────────────────────┬──────────────────────────────────────────────┘
                                            │
   scene JSON / scene program ─► validate_scene (DSL schema, limits, defaults)
                                            │
        ┌───────────────────────────────────▼──────────────────────────────────────────────┐
        │ visual/  meshgen (14 generators) → build_geometry (world transforms, normals)    │
        │   renderer: G-buffer rasteriser (near-plane clipping in camera space, z-buffer,   │
        │   perspective-correct attributes) · shadow map (PCF) · planar reflection pass ·   │
        │   PBR-ish shading + procedural textures · procedural sky/clouds · water shading   │
        │   (wave normals, Fresnel, reflection distortion, sun glints, foam) · ACES post    │
        └───────────────────────────────────┬──────────────────────────────────────────────┘
                                            │
                               PNG (real raster pixels) + diagnostics
```

Key source files:

| Path | Role |
|---|---|
| `src/zero_image/visual/mathutil.py` | vectors, rotations, look-at, sRGB/linear, value noise, fBm |
| `src/zero_image/visual/meshgen.py` | 14 parametric mesh generators + ear-clipping triangulation |
| `src/zero_image/visual/scene.py` | scene DSL defaults, validation, patch operations, persistent `SceneStore` |
| `src/zero_image/visual/renderer.py` | software rasteriser, shadows, reflections, shading, sky, water, post, diagnostics |
| `src/zero_image/visual/program.py` | sandboxed scene-program execution (AST checks, restricted builtins, subprocess timeout) |
| `src/zero_image/api/scene_api.py` | high-level `SceneAPI` + `dsl_reference()` |
| `src/zero_image/mcp_server.py` | MCP tools (official SDK v2 `MCPServer`, `structured_output=False`) |

More detail: [`docs/architecture/VISUAL_ENGINE.md`](docs/architecture/VISUAL_ENGINE.md),
[`docs/research/adr/ADR-006-visual-construction-engine.md`](docs/research/adr/ADR-006-visual-construction-engine.md).

## Honest status

* **Software:** complete and tested (74 tests: unit, integration, MCP e2e over stdio with the official SDK client and a raw JSON-RPC client).
* **Renderer:** CPU software rasteriser (numpy). 768×432 with ~34 k triangles and 120×120 ocean
  renders in ~12 s on the dev machine; 2× SSAA refinement ≈ 50 s.
* **Acceptance scene:** the fishing-boat sunset scene is built by a 200-line scene program and
  rendered through the MCP loop. Its diagnostics are reported honestly in
  [`docs/benchmarks/BENCHMARKS.md`](docs/benchmarks/BENCHMARKS.md).
* **What this is / is not:** it is a real 3D construction-and-rendering engine driven by an LLM's
  own visual programming — not a text-to-image diffusion model. It produces structured, lit,
  material-shaded 3D renders with water, sky, shadows and reflections; it is **not** a photoreal
  path tracer and does not claim photographic realism. Quality depends on the scene the LLM
  writes. No external image API or pretrained generator is involved.
* **Not a fishing-boat template:** nothing in the engine knows about boats or castles. They live
  only in `examples/scene_programs/`; the same tools build interiors, vehicles, landscapes, etc.

### Preserved earlier work (experimental, not on the default path)

The v0.2 Gaussian-Latent Diffusion stack is kept in the repository as optional/experimental code:
clean-room differentiable 2D Gaussian rasteriser (`engine/`, gradients verified by finite
differences), Gaussian-splat autoencoder, text encoder, latent DiT, DDPM/DDIM, Mode A
reconstruction, and splat refinement (`generation/`, `training/`, `optimization/`,
`experiments/ae/` checkpoints, `datasets/coco/`). Its 450-step CPU-trained diffusion model
produced coarse abstract textures that did not follow prompts; it is **not** the primary
generation workflow. `refine_render(mode="splat")` still exposes the splat optimiser, and
`scripts/train_ae.py`, `scripts/train_diffusion.py`, `scripts/generate.py` still work with the
old API (`zero_image.api.ZeroImageAPI`).

## Repository layout

```
src/zero_image/
  paint/         canvas.py (2D LLM canvas DSL) · blobs.py (gradient-descent blob painter)  ← primary path
  references/    store.py (LLM-supplied references + provenance, optional fallback search) · analyze.py (classical CV)
  compose/       scene.py (layered composition + history) · fusion.py (Poisson, Laplacian pyramids, colour transfer,
                 procedural completion) · render.py (raster target)
  evaluation.py  separate A/B/C evaluation
  visual/        mathutil.py · meshgen.py · scene.py · renderer.py · program.py   ← 3D construction engine
  api/           scene_api.py (SceneAPI, dsl_reference) · pipeline.py (experimental diffusion API)
  mcp_server.py  MCP tools (official SDK v2, 25 tools)
  engine/ optimization/ generation/ training/ assets/ jobs/                        ← differentiable rasteriser,
                 sparse Adam, densification, coarse-to-fine crops, Mode A reconstruction, GLD stack
examples/canvas_programs/  apple_2d.py · sunset_mountains.py
examples/scene_programs/   fishing_boat_sunset.py · castle_on_hill.py · apple.py · quote_text.py
scripts/         run_blob_paint_tests.py · run_generation_tests.py · run_boat_acceptance.py · minimal_mcp_client.py
                 smoke_mcp.py · generate.py · train_*.py · hw_bench.py · inspect_image.py
tests/           unit (incl. test_paint.py, test_visual_engine.py) · integration · e2e (MCP stdio)
docs/            architecture/ (BLOB_PAINTER.md, VISUAL_ENGINE.md) · research/adr/ · benchmarks/ · installation/ · development/
zero_image_mcp/  server launcher + MCP client configuration examples
experiments/ae/  GLD checkpoints, logs, validation grids
outputs/         acceptance renders, blob tests and reports (generated)
research/        upstream clone (study only, git-ignored) · legacy_procedural/ (retired v1 engine)
```

## Development

```bash
pytest tests/unit tests/integration -q
pytest tests/e2e -q                      # spawns the MCP server over stdio
python scripts/run_boat_acceptance.py    # full MCP acceptance loop
python scripts/inspect_image.py image.png
```

## Documentation

* [Blob painter architecture](docs/architecture/BLOB_PAINTER.md) · [ADR-007](docs/research/adr/ADR-007-blob-painter-text-to-blobs.md)
* [Retrieval-guided synthesis](docs/architecture/RETRIEVAL_SYNTHESIS.md) · [ADR-008](docs/research/adr/ADR-008-retrieval-guided-synthesis.md)
* [Visual engine architecture](docs/architecture/VISUAL_ENGINE.md)
* [ADR-006 — visual construction engine](docs/research/adr/ADR-006-visual-construction-engine.md)
* [ADRs](docs/research/adr/) · [architecture decision record](docs/research/ARCHITECTURE_DECISION.md)
* [Benchmarks & evaluation](docs/benchmarks/BENCHMARKS.md)
* [Installation](docs/installation/INSTALL.md) · [Development](docs/development/DEVELOPMENT.md)
* [Dataset provenance](datasets/PROVENANCE.md)

## Licence

MIT (see `LICENSE`). The upstream reference repository
[`sirioberati/gradient-descent-for-a-face`](https://github.com/sirioberati/gradient-descent-for-a-face)
declares no licence; only its techniques were re-implemented clean-room, no code copied.
