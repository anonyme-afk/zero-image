# TASKS — current state (v0.5.0)

## Completed

### v0.5 — retrieval-guided synthesis
- [x] references store/analysis, composition+fusion+render, evaluation, 11 MCP tools, speed presets.
- [x] Boat test (4 CC BY 2.0 refs): render 1.0 s, fast 13.4 s (PSNR 21.6/SSIM 0.61), balanced 47.5 s
      (PSNR 27.0/SSIM 0.88); portrait test (1 ref): render 0.6 s, fast 16.8 s (PSNR 22.2/SSIM 0.72),
      balanced 51.5 s (PSNR 30.4/SSIM 0.94).
- [ ] Visual polish of compositions (better masks, more references, layout iterations) — needs
      visual inspection by the user.

### v0.4 — blob painter (primary)
- [x] 2D canvas DSL + sandbox (`paint/canvas.py`), blob painter (`paint/blobs.py`),
      snapshots in reconstruction, 6 new MCP tools, tests, examples, docs, ADR-007.
- [x] Examples generated through MCP: apple (PSNR 30.24 / SSIM 0.855, 3000 blobs, 101.6 s),
      sunset (PSNR 28.07 / SSIM 0.887, 2800 blobs, 87.4 s), face (PSNR 29.46 / SSIM 0.894,
      3200 blobs, 116.0 s).
- Visual construction engine: scene DSL, 14 mesh generators, CPU software renderer (G-buffer,
  shadows, planar water reflection, procedural sky/clouds, PBR-ish shading, textures, ocean waves,
  foam, ACES/bloom/grade), diagnostics.
- Sandboxed LLM scene programs (`run_scene_program`) with AST checks + subprocess timeout.
- Persistent scenes/renders, supersampled `refine_render`, export PNG/JPEG/WebP.
- MCP server (official SDK v2) with 19 tools; JSON + image/png content blocks.
- Fishing-boat-at-sunset acceptance scene program + MCP-driven acceptance script and outputs.
- Generalisation example: castle-on-hill scene program (126 objects) → example render.
- Two independent MCP clients verified: official Python SDK client and a raw JSON-RPC 2.0 client.
- Tests: 66 pass (`pytest -q`), including 38 visual-engine unit tests and 4 MCP e2e tests.
- Docs: README, architecture, ADR-006, benchmarks §7, installation, development.
- Preserved experimental Gaussian-Latent Diffusion stack (rasteriser, autoencoder, diffusion,
  splat refinement, checkpoints, training scripts).

### v0.3.1 final tests
- [x] Apple image generated through MCP (scene program, 768×768, 2× SSAA) — readable as an apple by
      geometry/label map/colour statistics; awaiting human visual check.
- [x] Readable sentence "UNE IMAGE / VAUT MILLE MOTS" generated through MCP (1280×640, 2× SSAA);
      glyphs verified individually via ASCII rendering of the rendered luminance.
- [x] `scripts/run_generation_tests.py`, `examples/scene_programs/apple.py`, `quote_text.py`.

## Open / possible next steps
- Renderer: vectorise the water-grid and shadow-map rasterisation; add point-light shadows,
  refraction, area lights, more procedural textures.
- Sandbox: optional OS-level sandboxing (container / seccomp) for untrusted third-party programs.
- Diffusion stack: resume training on a GPU if a learned prior is ever wanted (currently abstract).
- Multi-host acceptance: exercise the same MCP server from a second vendor host (only two client
  implementations — official SDK and raw JSON-RPC — were exercised here).

## Known constraints
CPU-only Pentium N6000 (SSE4.2, 2c/4t), ~1 GB free RAM, no CUDA; numpy software rendering.
