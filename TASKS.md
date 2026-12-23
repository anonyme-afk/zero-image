# TASKS — current state (v0.3.0)

## Completed
- Visual construction engine: scene DSL, 14 mesh generators, CPU software renderer (G-buffer,
  shadows, planar water reflection, procedural sky/clouds, PBR-ish shading, textures, ocean waves,
  foam, ACES/bloom/grade), diagnostics.
- Sandboxed LLM scene programs (`run_scene_program`) with AST checks + subprocess timeout.
- Persistent scenes/renders, supersampled `refine_render`, export PNG/JPEG/WebP.
- MCP server (official SDK v2) with 19 tools; JSON + image/png content blocks.
- Fishing-boat-at-sunset acceptance scene program + MCP-driven acceptance script and outputs.
- Tests: 65 pass (`pytest -q`), including 38 visual-engine unit tests and 3 MCP stdio e2e tests.
- Docs: README, architecture, ADR-006, benchmarks §7, installation, development.
- Preserved experimental Gaussian-Latent Diffusion stack (rasteriser, autoencoder, diffusion,
  splat refinement, checkpoints, training scripts).

## Open / possible next steps
- Renderer: vectorise the water-grid and shadow-map rasterisation; add point-light shadows,
  refraction, area lights, more procedural textures.
- Sandbox: optional OS-level sandboxing (container / seccomp) for untrusted third-party programs.
- Diffusion stack: resume training on a GPU if a learned prior is ever wanted (currently abstract).
- Multi-client acceptance: exercise the same MCP server from a second independent MCP host.

## Known constraints
CPU-only Pentium N6000 (SSE4.2, 2c/4t), ~1 GB free RAM, no CUDA; numpy software rendering.
