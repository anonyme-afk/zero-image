# ZERO-IMAGE Roadmap — v0.5.0 (retrieval-guided synthesis + blob painter + visual construction engine)

## Done

### v0.5 — retrieval-guided synthesis (references → fusion → blobs)
- [x] LLM-supplied references with provenance (`add_reference` url/path/base64) + optional fallback
      search (Openverse/Wikimedia); never committed to the repo
- [x] Classical-CV analysis: GrabCut mask/saliency, dominant colours, lighting hint, texture,
      horizon, heuristic depth hint
- [x] Layered editable compositions + history; fusion: alpha blend modes, Laplacian-pyramid
      multiband, Poisson seamless cloning, Reinhard colour transfer, procedural completion
- [x] Raster target renderer feeding the unchanged Gaussian blob painter; speed presets
      fast (≈7–13 s) / balanced / high
- [x] Separate A/B/C evaluation + MCP tools (36 total) + tests + docs + ADR-008
- [x] Experiments via MCP with real CC BY 2.0 references: fishing boat (4 refs) and portrait (1 ref)

### v0.4 — gradient-descent blob painter (primary path)
- [x] ADR-007: blob painter from LLM instructions (no photo) becomes the primary generation path
- [x] 2D canvas DSL (sandboxed LLM program → target raster): backgrounds solid/linear/radial,
      layers ellipse/rect/polygon/line/noise/vignette/grain, opacity/feather/rotation/blend
- [x] Blob painter: random Gaussian blobs from noise → differentiable rasteriser → L1+SSIM →
      sparse Adam → coarse-to-fine stages → random crops → error-driven densification → snapshots
- [x] MCP tools: get_canvas_reference, paint_canvas, paint_blobs, generate_blobs, list_paintings,
      get_painting (25 tools); paint_blobs also accepts any render_id as source
- [x] Snapshots/filmstrip (step 0 noise → final) + compare sheet + PSNR/SSIM/loss metrics
- [x] Examples: apple_2d canvas → 160×160, 240 steps, 300→3000 blobs, 101.6 s, PSNR 30.24,
      SSIM 0.855; sunset_mountains canvas → 192×128, 220 steps, 300→2800 blobs, 87.4 s,
      PSNR 28.07, SSIM 0.887 (both via MCP generate_blobs)
- [x] Tests: tests/unit/test_paint.py (7) + MCP e2e canvas/blob test
- [x] Human face test: `examples/canvas_programs/portrait_face.py` (57 layers) → MCP
      generate_blobs 176×220, 240 steps, 300→3200 blobs, 116.0 s, PSNR 29.46, SSIM 0.894

### v0.3 — visual construction engine (primary path)
- [x] ADR-006: LLM-directed visual construction replaces diffusion as the default workflow
- [x] Scene JSON DSL with validation, defaults, limits and patch operations (`visual/scene.py`)
- [x] 14 parametric mesh generators: box, sphere, ellipsoid, cylinder, cone, torus, plane, disc,
      heightfield, lathe, loft, tube, extrude, custom mesh (`visual/meshgen.py`)
- [x] CPU software 3D renderer (`visual/renderer.py`): camera-space near-plane clipping, z-buffered
      G-buffer with perspective-correct attributes, shadow maps (PCF), planar water reflection pass,
      PBR-ish shading (Lambert + normalised specular + Schlick Fresnel), procedural textures
      (wood, planks, brick, stone, metal, rust, fabric, rope, terrain, noise), procedural sky with
      sun disc/glow/halo and fBm clouds, wave-displaced ocean with analytic normals, Fresnel,
      distortion, sun glints and foam, fog, ACES tonemap, bloom, grade, vignette, grain
- [x] Render diagnostics: luminance/contrast/edges/saturation/clipping, per-object visibility,
      coverage, bbox, depth, warnings — usable by models without vision
- [x] Sandboxed LLM scene programs (`run_scene_program`): AST whitelist, restricted builtins +
      math, isolated subprocess, 10 s hard timeout, JSON-only output
- [x] `SceneAPI` with persistent scenes (`scene_<id>`), renders index, inspect, supersampled
      `refine_render` (2×/3× SSAA) + experimental splat mode, export PNG/JPEG/WebP
- [x] MCP server rewritten on the official SDK v2 (19 tools, `structured_output=False` for images)
- [x] Fishing-boat-at-sunset acceptance scene as an LLM-style scene program (61 objects, 33 780
      triangles, ocean, sunset sky, 13 materials) rendered through the real MCP loop
- [x] `scripts/run_boat_acceptance.py`: MCP stdio end-to-end loop (program → render → inspect →
      modify → render → refine → export) with report + comparison sheet (~77 s)
- [x] Second, unrelated scene program `examples/scene_programs/castle_on_hill.py` (126 objects,
      30 340 triangles, heightfield hill, towers, battlements, lake) → `assets/examples/castle_on_hill_sunset.png`
- [x] Second independent MCP client without SDK (`scripts/minimal_mcp_client.py`, raw JSON-RPC 2.0
      over stdio) → same server, same tools, image content block verified
- [x] Tests: `tests/unit/test_visual_engine.py` (38 tests), rewritten `tests/e2e/test_mcp_server.py`
      (3 stdio tests incl. sandbox) + `tests/e2e/test_minimal_jsonrpc_client.py` → 66 tests pass
- [x] Docs: README, `docs/architecture/VISUAL_ENGINE.md`, ADR-006, benchmarks §7

### v0.2 — Gaussian-Latent Diffusion stack (preserved as experimental)
- [x] Clean-room differentiable Gaussian rasteriser (gradients verified by finite differences),
      GaussianModel, SparseAdam, L1/SSIM/gradient losses, coarse-to-fine schedule, densification
- [x] Mode A reconstruction (PSNR 18.29 / SSIM 0.566 at 256², 160 steps)
- [x] COCO val2017 subset (5 000 images 64×64, 25 014 captions) + provenance manifest
- [x] Tokenizer, text encoder, Gaussian-splat autoencoder (val PSNR 18.67 / SSIM 0.563), latent DiT,
      DDPM/DDIM; diffusion 450 steps (MSE 1.31 → 0.095)
- [x] `ZeroImageAPI`, jobs, assets, `scripts/train_*.py`, `scripts/generate.py` still working

### v0.3.1 — final generation tests
- [x] `mottle` procedural texture (organic mottling); supersampling buffer cap raised to 3072 px
- [x] Apple scene program (parametric apple mesh, stem, veined leaf, table, studio lights) → final
      image via MCP (`assets/examples/final_test_apple.png`, 768×768, 2× SSAA, PSNR 36.74)
- [x] Readable sentence "UNE IMAGE / VAUT MILLE MOTS" via a hand-built stick typeface of flat
      quads → final image via MCP (`assets/examples/final_test_quote_text.png`, 1280×640, 2× SSAA)
- [x] `scripts/run_generation_tests.py` (MCP stdio) + report `docs/benchmarks/final_generation_tests_report.json`

## Next / known limits

- Renderer: no path tracing or global illumination; shadows only from one directional light; point
  lights do not cast shadows; water reflection is planar (no refraction); textures are procedural.
- Performance: water grid and shadow map dominate CPU time; a vectorised water rasteriser and a
  numpy shadow-map would cut render time further.
- Sandbox: defence-in-depth AST + builtins + subprocess timeout; not a formally verified capability
  sandbox (documented in `docs/architecture/VISUAL_ENGINE.md` §5).
- Diffusion stack: still undertrained (abstract outputs); would need GPU-scale training to be useful.
- Multi-client acceptance (e.g. Claude Desktop + another host) is documented and the server is
  provider-agnostic; only the official MCP Python client was exercised in CI on this machine.
