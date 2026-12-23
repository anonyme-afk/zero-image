# Development

## Layout
- `src/zero_image/visual/` — **primary engine**: `mathutil.py` (vectors, noise, colour),
  `meshgen.py` (14 mesh generators), `scene.py` (DSL validation, patch ops, `SceneStore`),
  `renderer.py` (G-buffer rasteriser, shadows, reflection, shading, sky, water, post, diagnostics),
  `program.py` (sandboxed scene-program execution)
- `src/zero_image/api/scene_api.py` — `SceneAPI` + `dsl_reference()`
- `src/zero_image/mcp_server.py` — MCP tools (official SDK v2 `MCPServer`)
- `src/zero_image/engine/`, `optimization/`, `generation/`, `training/` — preserved experimental
  Gaussian-Latent Diffusion stack (differentiable rasteriser, autoencoder, diffusion, refinement)
- `src/zero_image/{assets,jobs,api/pipeline.py}` — product layer for the experimental stack
- `examples/scene_programs/` — example LLM-authored scene programs
- `scripts/` — `run_boat_acceptance.py`, `smoke_mcp.py`, `generate.py`, `train_*.py`,
  `inspect_image.py`, `hw_bench.py`
- `research/legacy_procedural/` — retired v1 vector engine (not imported anywhere)

## Invariants
1. No external image generation API and no pretrained image-generation weights.
2. No SVG/vector/template shortcut in the visual engine: pixels come from the rasteriser.
3. No subject-specific code in the engine (the fishing boat lives only in an example program).
4. Invalid DSL input raises `SceneError` with a precise message (never silently ignored).
5. Scene programs run only in the restricted namespace / subprocess sandbox.
6. No code copied from the upstream reference repository (no licence).

## Debugging renders
`python scripts/inspect_image.py path.png` prints an ASCII luminance map, colour-region map and
statistics. `render_scene` also returns diagnostics: per-object visible pixels, coverage, bbox,
mean depth/luminance, and warnings (not visible, low contrast, clipped highlights, …).

## Tests
- `tests/unit/test_visual_engine.py` — math helpers, all mesh generators, DSL validation,
  patch operations, wave function, renderer smoke + water, near-plane clipping, sandbox
  (valid program, hostile programs, timeout).
- `tests/e2e/test_mcp_server.py` — real MCP stdio server: discovery/status/DSL reference,
  build→render→modify→inspect→refine→export→status, run_scene_program + sandbox rejection.
- `tests/unit` (others) and `tests/integration` cover the preserved GLD stack.
- `scripts/run_boat_acceptance.py` — full acceptance loop through the MCP server.
