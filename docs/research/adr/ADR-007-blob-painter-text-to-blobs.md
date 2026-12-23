# ADR-007 — Gradient-descent blob painter as the primary generation path

* Status: **Accepted** (supersedes ADR-006 for the default generation path; the 3D scene engine
  remains available as a target source and toolset)
* Date: 2026-12

## Context

The user requirement is now explicit: ZERO-IMAGE must be built on the method demonstrated by
`sirioberati/gradient-descent-for-a-face` — thousands/tens of thousands of coloured Gaussian
blobs starting from noise and optimised by gradient descent (Adam, coarse-to-fine, crops,
error-driven densification) until they paint an image in real pixels — **not** a 3D model rendered
to PNG. The difference: the upstream method takes a photo as input; ZERO-IMAGE must take **the
LLM's text instructions** as input (no image goes in) and output the blob painting.

The upstream repository has **no licence** (`license: null`). It was cloned unmodified under
`research/upstream/` (git-ignored) for study only; no code was copied. Our existing clean-room
components (`engine/rasterizer.py`, `engine/gaussian_model.py`, `optimization/*`,
`generation/reconstruction.py`) already implement the blob-training loop (validated in Mode A
reconstruction: PSNR 18.29 / SSIM 0.566 at 256², 160 steps).

## Decision

1. **Input = LLM instructions, no photo.** Add a sandboxed **2D canvas DSL** (`paint/canvas.py`):
   the LLM writes a Python program assigning a `canvas` dict (background solid/linear/radial;
   layers ellipse/rect/polygon/line/noise/vignette/grain with opacity, feather, blend modes,
   rotation). The engine rasterises it into a **target image** (`target_<id>`).
2. **Output = gradient-descent blob painting.** `paint/blobs.py` wraps the clean-room optimiser:
   random Gaussian blobs from noise → differentiable rasteriser → L1+SSIM loss → sparse Adam →
   coarse-to-fine stages → random crops → error-driven densification → snapshots. The returned PNG
   is the blob painting; a filmstrip shows step 0 (noise) → final; metrics (PSNR/SSIM, blob count,
   loss curve, steps) are returned.
3. **MCP exposure**: `get_canvas_reference`, `paint_canvas`, `paint_blobs`, `generate_blobs`,
   `list_paintings`, `get_painting` (25 tools total). `paint_blobs` also accepts any `render_id`
   from the 3D engine as `source_id`.
4. **3D scene engine preserved** (scene DSL, software renderer, refine_render) as an alternative
   target generator and for structured 3D content; it is no longer the only way to obtain pixels.
5. **Snapshots** added to `ReconstructionConfig` (`snapshot_steps`, `snapshot_max_side`) to render
   the noise → painting filmstrip.

## Consequences

* ZERO-IMAGE now produces images that are literally tens of thousands of soft colour blobs painted
  by gradient descent, matching the upstream technique, while the input remains natural-language
  instructions relayed by an LLM through MCP.
* On the CPU-only dev machine the practical budget is ~128–192 px, 200–300 steps and 300–3 000
  blobs (≈35–100 s). The same code scales to more blobs/steps/resolution on GPU hardware.
* Fidelity is bounded by the LLM's canvas and by the optimisation budget; the blob painter does
  not invent content beyond the target.
* Tests: `tests/unit/test_paint.py` (canvas DSL, sandbox, blob painter, filmstrip/compare) and
  `tests/e2e/test_mcp_server.py::test_mcp_canvas_and_blob_painter`.
