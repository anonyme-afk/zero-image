# Changelog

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
