# ADR-006 — Model-agnostic visual construction engine as the primary path

* Status: **Accepted** (supersedes ADR-005 for the default generation workflow; ADR-005's
  components are preserved as experimental/optional)
* Date: 2026-12

## Context

ADR-005 made Gaussian-Latent Diffusion the primary engine: a Gaussian-splat autoencoder, a text
encoder and a latent diffusion transformer trained from scratch on a CPU-only machine. The
pipeline ran end to end (prompt → PNG via MCP) and was honest about its limits, but the
450-step diffusion model produced coarse abstract textures whose statistics were nearly identical
across the 10 required prompts: no recognisable objects and no prompt adherence.

The product requirement was then clarified: ZERO-IMAGE must not try to be another text-to-image
model. Any capable external LLM already understands language, reasons about composition and can
write code. ZERO-IMAGE should be the **visual construction and rendering engine** those LLMs drive
through MCP, producing real raster pixels from geometry, materials, lighting, water and sky — with
iterative refinement and no SVG shortcut.

## Decision

1. **Primary path: LLM-directed visual construction.**
   * A declarative **scene JSON DSL** (`build_scene`, `modify_scene`, `add_geometry`,
     `set_material`, `set_lighting`, `set_camera`, `render_scene`, `inspect_render`,
     `refine_render`, `export_image`, `get_scene`, `list_scenes`, `get_scene_dsl_reference`).
   * A **sandboxed Python scene-program** tool (`run_scene_program`) so the LLM can *write code*
     that generates geometry procedurally (lofts, lathes, tubes, arrays), executed in an isolated
     subprocess with a hard timeout and a restricted namespace.
   * A CPU **software 3D renderer** in numpy: camera-space near-plane clipping, z-buffered G-buffer
     with perspective-correct attributes, shadow maps with PCF, planar water reflection pass,
     PBR-ish shading with procedural textures, procedural sky/clouds, displaced ocean with wave
     normals/Fresnel/foam/sun glints, ACES tonemap + bloom + grade, and render diagnostics.
2. **Persistent scenes and iterative loop.** Scenes get `scene_<10hex>` ids stored as JSON; renders
   are stored with diagnostics so models without vision can still make structured corrections.
3. **Refinement.** `refine_render` defaults to supersampled anti-aliasing (2×/3× re-render +
   Lanczos). The Gaussian-splat optimiser is kept as `mode="splat"`.
4. **Preserve, do not delete, the GLD stack.** `engine/`, `optimization/`, `generation/`,
   `training/`, `experiments/ae/`, `datasets/` remain importable and tested; the old API
   (`ZeroImageAPI`) and training scripts still work. They are not on the visual-engine path.
5. **No provider-specific behaviour** in the engine or MCP server.

## Consequences

* Image quality now depends on the scene the LLM writes, not on the amount of training compute;
  the engine runs in seconds per render on a CPU-only machine.
* The engine is general: nothing is boat-specific. The fishing-boat acceptance scene is a scene
  program (`examples/scene_programs/fishing_boat_sunset.py`).
* The renderer is a rasteriser with approximations (no path tracing, no global illumination,
  procedural rather than photographic textures); photorealism is not claimed.
* Sandboxing is defence-in-depth (AST whitelist + restricted builtins + subprocess timeout), not a
  formally verified capability system.
* Documentation, tests and benchmarks are updated: `docs/architecture/VISUAL_ENGINE.md`,
  `tests/unit/test_visual_engine.py`, `tests/e2e/test_mcp_server.py`,
  `scripts/run_boat_acceptance.py`, `docs/benchmarks/BENCHMARKS.md` §7.
