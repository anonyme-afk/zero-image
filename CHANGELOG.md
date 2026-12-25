# Changelog

## 0.6.0 — Text-to-image core: continuous-field 2D renderer + generate_image MCP workflow
- **Added** `zero_image.visual.field2d`: a 2D *continuous-field* renderer (signed-distance shapes →
  raised relief → normals → directional/point/ambient lighting with GGX specular, cast shadows,
  ambient occlusion, procedural micro-noise, rough/metal environment reflections, DOF, bloom,
  filmic tone-map, grain). The default text-to-image path — 2D images that are *lit*, not flat
  vector polygons.
- **Added** `zero_image.api.generation_api.GenerationAPI`: persistent generations (`gen_<id>`),
  `generate_image(prompt, width, height, quality, seed, scene=None, program=None)`,
  `refine_image` (new revision, history kept), `get/list/export`.
- **Added** `zero_image.paint.prompt_compile`: deterministic keyword→field-scene compiler used
  only as a fallback when no LLM program is supplied (`quality_path="heuristic"`).
- **Added** `zero_image.paint.procedural` + `library`: the sandboxed paint-program API from the
  2D colour path (kept as an optional illustration engine; vector look, not the default).
- **Added** `zero_image.visual.sdf`: optional implicit-3D CPU sphere tracer (kept experimental,
  selected with `renderer="sdf"`, not the default).
- **Added** 6 MCP tools (42 total): `get_visual_program_guide`, `generate_image`, `refine_image`,
  `get_generation`, `list_generations`, `export_generation`.
## [0.6.2] — physics-leaning realism layers (bump, subsurface wrap, DOF from z-buffer, light bleed)

- **Added** `bump` material key (0..6): the quilted texture's luminance gradient tilts the surface normal
  before lighting (measured mean gradient ×1.59 on a wood panel).
- **Added** `sss` material key (0..1): subsurface wrap lighting with a warm red-shifted terminator
  (skin / wax / marble); measured mean +4.3 %, p95 +7.4 % on a skin probe.
- **Added** scene z-buffer in the field renderer; `camera.dof` + `camera.focus` now blur by normalised
  scene depth (background gradient ×0.71), and `camera.bleed` re-injects blurred scene colour into
  shadowed pixels as a cheap fake GI (+42 % mean in a dark lamp probe).
- Research note extended with consulted sources (Chaos photorealism intro, CG World guide, Deep Image
  Prior) and the honest conclusion: without a trained model or reference photos, physics + LLM-authored
  detail is the only viable path.
- `get_visual_program_guide` documents `bump`, `sss`, `camera.dof/focus/bleed`.
- Tests: `test_bump_sss_dof_bleed` — `tests/unit/test_generation_field.py` 11 passed.

## [0.6.1] — photographic camera pass + anisotropic fiber (fur/hair/grass) layer

- **Added** `scripts/ab_camera_pass.py` + `docs/benchmarks/ab_camera_pass_v061.md`: A/B of the camera
  pass (shadow floor p05 +61 % on the castle scene, highlights slightly extended, global edge density down).
- **Enriched** `boat` builder (hull stripe, 3 portholes, 2 fishing rods, flag, wake ellipses; 16 shapes).
- **Enriched** `anime_bust` (18 -> 35 shapes: eyebrows, blush, fringe strands, long side locks, hair highlight,
  neck shadow) and `dog_bust` (whiskers, brows, cheek fur strokes, tongue, collar, tag).
- **Tuned** portrait post (camera pass on, exposure 1.22), interior lighting/exposure in the benchmark,
  and richer `sports_car` (+12 shapes) / `spaceship` (+25 shapes) builders.
- **Added** `zero_image.visual.field_library` (exposed to sandboxed scene programs as `fl`): field-scene
  building blocks — `compose`, `sky_*`, `light_*`, `camera_post`, `mountains`, `sea`, `boat`, `forest`,
  `city_night`, `castle`, `sports_car`, `spaceship`, `library_interior`, `underwater_reef`, `anime_bust`,
  `dog_bust`. `get_visual_program_guide` lists them.
- **Added** `scripts/run_generation_benchmark_llm.py` + `docs/benchmarks/generation_benchmark_llm_v061.md`:
  the 10 acceptance prompts rendered from LLM-authored programs (7-187 shapes, edge density 0.085-0.221,
  3.3-28.9 s draft) next to the heuristic floor (0.029-0.035).
- Tests: `test_field_library_sandbox_fl` — `tests/unit/test_generation_field.py` 10 passed.

- **Added** `zero_image.visual.quilting`: training-free texture synthesis — 10 procedural micro-tiles
  (wood, marble, fabric, ripple, stone, bark, sand, cloud, leaf, water) expanded with Efros-Freeman
  image quilting (SSD patch selection + dynamic-programming minimum-error boundary cuts, cached).
  Exposed as material keys `tex`, `tex_scale`, `tex_strength`, `tex_seed`: the quilted texture modulates
  albedo inside the shape only (measured 5x local contrast on a wood panel vs a plain one).
- Tests: `test_quilting_texture_and_material_tex` — `tests/unit/test_generation_field.py` 9 passed.

- **Added** `zero_image.visual.photo`: a photographic post pipeline applied when a field scene sets
  `post.camera` (true or a config dict):
  - ACES filmic tonemap (Narkowicz fit) instead of the linear soft shoulder;
  - photographic shadow fill (fake GI tinted by the scene average);
  - large-radius local micro-contrast;
  - radial chromatic aberration (R/B channel shift), lens flare on highlights,
    cos^4 optical vignette, luminance+chroma sensor grain (stronger in shadows);
  - `fiber_layer()`: vectorised anisotropic strands (Kajiya-Kay-like sheen along the key light)
    composited inside a shape's coverage only.
- **Added** multi-scale fibers: two passes per shape (long sparse undercoat + short dense guard hairs).
- **Added** material keys `fiber` (density 0..6), `fiber_length`, `fiber_width`,
  `fiber_flow` (radial | down | up | angle:<deg>), `fiber_origin`, `fiber_tint`, `fiber_sheen`:
  fur / hair / grass / wool strands are generated per shape in the renderer, inheriting the
  shaded base luminance so they follow the lighting.
- `get_visual_program_guide` documents both; cat portrait scene now uses fiber fur + camera pass
  (edge density 0.028 -> 0.058 at 640x640).
- Tests: `test_camera_pass_and_fibers` (ACES monotonicity, camera pass changes pixels and stays in
  [0,1], fibers masked to coverage, fibers raise local texture) — `tests/unit/test_generation_field.py`
  8 passed.
- Honest note: this is a photographic *finish* (tonemap + lens + grain + fur strands) on top of the
  same shaded-relief geometry. It reads less "CG/SVG", but it is not a diffusion-grade photograph.

- **Added** `zero_image.paint.anatomy.head_scene(...)`: a procedural human-head construction system
  (~180 lit relief shapes: skull, brow ridge, eye sockets, eyeballs with iris/pupil/catchlights, lids,
  lashes, eyebrow strands, nose bridge/tip/alae/nostrils, philtrum, lips, cheekbones, jaw, chin,
  nasolabial folds, ears, neck, collar, shoulders, hair masses + individual strands, optional beard,
  glasses, age lines; studio/sunset/night/dramatic lighting) exposed as `generate_image(portrait={...})`
  and `refine_image(generation_id, portrait={...})` — a *detailed* face instead of simple ellipses.
- **Perf** field renderer: SDF evaluation windowed per shape, normals from the SDF gradient,
  3-octave noise, key-light-only shadow pass, sRGB→linear colour pipeline — a 185-shape portrait now
  renders in 2.4-3.7 s (draft) instead of 17 s.
- **Note** the default `generate_image` path uses no reference photo, no web image search and no
  photographic compositing: the connected LLM authors the visual program, the engine renders it.

## 0.5.1 — Two requested images (dolphin in a house, populated house block)
- **Added** acceptance scripts driven through the real MCP server: `scripts/run_reference_dolphin_test.py`
  (living room + dolphin cut out with GrabCut, flipped, contact shadow, floor reflection) and
  `scripts/run_reference_block_test.py` (row of houses + two crowd layers + haze/vignette/grain).
- **Added** example images `assets/examples/dolphin_house_{01_target,02_blob_high}.png` and
  `assets/examples/house_block_{01_target,02_blob_high}.png`; benchmark section 10.
- **Fixed** `visual/renderer.py` `_fresnel` broadcasting for 2-D `f0` / 1-D `cos_theta`.
- **Note** reference photographs are never committed (they stay in the git-ignored `outputs/`);
  only provenance records and derived images are published.

## 0.5.0 — Retrieval-guided visual synthesis
- **Added** `zero_image.references`: LLM-supplied references with provenance (`add_reference` from
  URL/path/base64), optional fallback search (Openverse/Wikimedia), classical-CV analysis (GrabCut
  mask + saliency fallback, dominant colours, lighting hint, texture, horizon, depth hint).
- **Added** `zero_image.compose`: persistent editable layered compositions (+ history, patch ops),
  fusion (alpha blend modes, Laplacian-pyramid multiband, Poisson seamless cloning, Reinhard
  colour transfer, procedural water/haze/glow/shadow/reflection/vignette/grain/grade) and raster
  target rendering.
- **Added** `zero_image.evaluation`: separate A (references) / B (composition) / C (Gaussian
  fidelity) evaluation.
- **Added** speed presets for the blob painter: `quality="fast"` (≈7–13 s), `balanced`, `high`.
- **Added** 11 MCP tools (36 total): add_reference, search_references, list_references,
  get_reference, analyze_reference, create_composition, get_composition, list_compositions,
  modify_composition, render_composition, evaluate_composition.
- **Added** retrieval-guided experiments driven through MCP with real CC BY 2.0 references
  (fishing boat: 4 references; portrait: 1 reference), reports in `docs/benchmarks/`, docs
  `docs/architecture/RETRIEVAL_SYNTHESIS.md`, ADR-008, tests.

## 0.4.1 — Human face blob-painting test
- **Added** `examples/canvas_programs/portrait_face.py` (57-layer 2D portrait: face, eyes, brows,
  nose, lips, hair, neck, shoulders) and its blob-painting test in `scripts/run_blob_paint_tests.py`.
- **Added** example images `assets/examples/blob_face_{target,painting,filmstrip}.png` and report
  `docs/benchmarks/blob_painting_face_report.json` (176x220, 240 steps, 3 200 blobs, PSNR 29.46,
  SSIM 0.894).

## 0.4.0 — Gradient-descent blob painter (LLM instructions -> blobs, no photo)
- **Added** `zero_image.paint`: 2D canvas DSL (sandboxed LLM program -> target raster) and the
  gradient-descent blob painter (Gaussian blobs from noise, sparse Adam, coarse-to-fine, crops,
  error-driven densification, snapshots/filmstrip, compare sheet).
- **Added** MCP tools: `get_canvas_reference`, `paint_canvas`, `paint_blobs`, `generate_blobs`,
  `list_paintings`, `get_painting` (25 tools total); persistent targets/ and paintings/ stores.
- **Added** snapshots to `ReconstructionConfig` (step 0 noise -> final filmstrip).
- **Generalised** the sandbox to any output variable (`scene` or `canvas`).
- **Added** canvas examples (`apple_2d.py`, `sunset_mountains.py`), `scripts/run_blob_paint_tests.py`,
  example images (targets, paintings, filmstrips) and reports; docs: `docs/architecture/BLOB_PAINTER.md`,
  ADR-007, benchmarks §8.
- **Added** tests: `tests/unit/test_paint.py` (7) and MCP e2e canvas/blob test.

## 0.3.1 — Final generation tests (apple, readable sentence)
- **Added** procedural texture `mottle` (fBm mottling + warm hue streaks) for organic surfaces.
- **Changed** `refine_render` supersampling buffer cap 1536 → 3072 px (2× SSAA up to 1280×640 /
  768×768 scenes).
- **Added** scene programs `examples/scene_programs/apple.py` (parametric apple mesh, stem, leaf,
  table, studio lighting) and `examples/scene_programs/quote_text.py` (hand-built stick typeface,
  flat quads, "UNE IMAGE / VAUT MILLE MOTS").
- **Added** `scripts/run_generation_tests.py` driving both tests through the MCP stdio server
  (run_scene_program → inspect_render → refine_render(high) → export_image) and example images
  `assets/examples/final_test_apple*.png`, `final_test_quote_text*.png`.

## 0.3.0 — Model-agnostic visual construction engine (primary path)
- **Added** `zero_image.visual`: scene JSON DSL with validation/defaults/patch operations, 14
  parametric mesh generators (box, sphere, ellipsoid, cylinder, cone, torus, plane, disc,
  heightfield, lathe, loft, tube, extrude, mesh), and a CPU software 3D renderer (camera-space
  near-plane clipping, z-buffered G-buffer, shadow maps with PCF, planar water reflection pass,
  PBR-ish shading with procedural textures, procedural sky/clouds/sun, wave-displaced ocean with
  Fresnel, sun glints and foam, fog, ACES tonemap, bloom, grade, vignette, grain, diagnostics).
- **Added** `run_scene_program` MCP tool: sandboxed execution of LLM-written Python scene programs
  (AST whitelist, restricted builtins + math, isolated subprocess, 10 s hard timeout).
- **Added** persistent scenes (`scene_<id>`), render store with diagnostics, `inspect_render`,
  supersampled `refine_render` (2×/3× SSAA + Lanczos; splat mode kept as experimental),
  `export_image` (PNG/JPEG/WebP).
- **Rewritten** MCP server (official SDK v2) with 19 tools; returns JSON + `image/png` content.
- **Added** fishing-boat-at-sunset acceptance scene program, `scripts/run_boat_acceptance.py`
  (MCP stdio end-to-end loop), acceptance outputs, architecture doc, ADR-006, benchmarks §7.
- **Added** generalisation example `examples/scene_programs/castle_on_hill.py` and a second,
  SDK-free MCP client (`scripts/minimal_mcp_client.py`, raw JSON-RPC 2.0 over stdio).
- **Added** `tests/unit/test_visual_engine.py` (38 tests) and rewritten MCP e2e tests → 66 tests.
- **Preserved** the v0.2 Gaussian-Latent Diffusion stack as experimental/optional code and API.
- Version bumped to 0.3.0.

## 0.2.0 — Engine rebuild (Gaussian-Latent Diffusion)
- **Removed** the v1 procedural vector engine from the generation path (moved to `research/legacy_procedural/`).
- **Added** clean-room differentiable 2D Gaussian rasteriser (`engine/rasterizer.py`), Gaussian model,
  sparse Adam, SSIM/L1/gradient losses, coarse-to-fine schedules, random crops, error-driven densification.
- **Added** Mode A reference-guided reconstruction (`generation/reconstruction.py`).
- **Added** from-scratch Gaussian-splat autoencoder (patch splat codec + global decode), text encoder
  with hashed OOV words, latent diffusion transformer (adaLN-Zero), DDPM training and DDIM sampling.
- **Added** splat refinement stage (optimisation-based super-resolution, no reference image).
- **Added** training scripts, dataset provenance manifest (COCO val2017 subset), checkpoints/resume.
- **Rewritten** MCP server for the new engine (generate/edit/upscale/refine/reconstruct/status/cancel/list).
- **Changed** quality tiers: draft/fast/balanced/high/ultra control real refinement work.
- MCP server directory renamed `mcp/` → `zero_image_mcp/` so it does not shadow the `mcp` SDK.

## 0.1.0 — Initial research skeleton (superseded)
- Procedural vector illustration engine (rejected), scene compiler, research notes.
