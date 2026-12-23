# ZERO-IMAGE blob painter — text instructions → gradient-descent blob painting

Version 0.4.0. This is the primary generation path: **no photo goes in**; the LLM's instructions
(a 2D canvas program) are rasterised into a target image, and tens of thousands of soft Gaussian
blobs start from noise and learn that target by gradient descent — the method demonstrated by
[`sirioberati/gradient-descent-for-a-face`](https://github.com/sirioberati/gradient-descent-for-a-face).

> Licence note: the upstream repository declares **no licence** (`license: null`). It was cloned
> unmodified under `research/upstream/` (git-ignored) for study only. **No upstream code was copied**;
> everything here is our own clean-room implementation (`engine/`, `optimization/`,
> `generation/reconstruction.py`, `paint/`).

## Pipeline

```
LLM (any provider) ──► 2D canvas program (sandboxed Python, variable `canvas`)
                              │  paint_canvas / generate_blobs
                              ▼
                     canvas.py: layers → target raster PNG (target_<id>)
                              │  paint_blobs
                              ▼
      gradient-descent blob painter (reconstruction.py):
        · 1,500-style random init: N0 blobs, random pos / log-scale / rot / colour, opacity 0
        · render with our differentiable 2D Gaussian rasteriser (PyTorch, clean-room)
        · loss = L1 + SSIM (+ gradient) against the target, at several resolutions
        · sparse Adam per-blob step counts; coarse-to-fine stages (whole frame → random crops)
        · error-driven densification: new blobs where the error is largest
        · snapshots (step 0 noise → … → final) for the filmstrip
                              ▼
        blob painting PNG + filmstrip PNG + compare PNG + metrics (PSNR, SSIM, loss curve)
```

## 1. The LLM's instructions: 2D canvas DSL (`paint/canvas.py`)

A canvas program is sandboxed Python (same restrictions as scene programs: `math` + safe builtins,
no imports / I/O / dunder attributes, isolated subprocess, 10 s timeout) that assigns a dict:

```python
canvas = {
  "name": "red apple (2D canvas)",
  "width": 160, "height": 160,
  "background": {"type": "radial", "center": [0.5, 0.42], "radii": [0.95, 0.95],
                 "colors": [[0.16, 0.13, 0.12], [0.035, 0.03, 0.04]]},
  "layers": [
    {"type": "ellipse", "center": [0.50, 0.555], "radii": [0.265, 0.255],
     "color": [0.74, 0.095, 0.06], "feather": 0.05},
    {"type": "line", "points": [[0.50, 0.33], [0.525, 0.215]], "width": 0.024,
     "color": [0.30, 0.18, 0.07], "feather": 0.15},
    {"type": "ellipse", "center": [0.405, 0.45], "radii": [0.040, 0.058], "rotation": -28,
     "color": [1.0, 0.93, 0.84], "opacity": 0.85, "feather": 0.45, "blend": "add"},
  ],
}
```

* Coordinates: `x` 0→1 left→right, `y` 0→1 top→bottom; colours `[r,g,b]` in 0..1 (sRGB) or 0..255.
* Backgrounds: `solid`, `linear` (p0→p1, 1–16 colour stops), `radial`.
* Layers (up to 400): `ellipse`, `rect`, `polygon`, `line`, `noise` (fBm), `vignette`, `grain`.
* Per layer: `opacity`, `feather` (soft edge), `blend` ∈ `normal | add | multiply | screen`,
  `rotation` for ellipse/rect, `closed` for line.
* Rasterised with numpy + Pillow (2× supersampled masks for polygons/lines); fully deterministic.
* `get_canvas_reference` returns the complete machine-readable reference over MCP.

## 2. The gradient-descent blob painter (`paint/blobs.py` + `generation/reconstruction.py`)

* **Blob = 9 numbers**: position (2), log-scale (2), rotation (1), colour logits (3), opacity logit (1).
* **Start from noise**: `GaussianModel.init_random(n_initial, seed)` — random positions, sizes,
  rotations, colours; opacity starts fully transparent (logit 0.0 → sigmoid 0.5; amp clamp).
* **Rasteriser**: `engine/rasterizer.py` — anisotropic 2D Gaussians, normalised alpha accumulation
  `cov = 1 − exp(−Σw)`, size-bucketed patch scatter, perspective-free image plane; gradients to
  all 9 parameters verified by finite differences (`tests/unit/test_rasterizer.py`).
* **Optimiser**: `optimization/adam_optimizer.py` — sparse Adam with per-blob step counters
  (`β1=0.9, β2=0.99`), per-parameter learning rates, LR decay in the second half of training.
* **Loss**: `optimization/losses.py` — L1 + SSIM (0.8/0.2) above `ssim_from_width`, plus gradient
  term; plain L1 during the coarse stage.
* **Coarse-to-fine**: `optimization/multiscale.py` — for targets ≤128 px: 64 px whole frame (35 %
  of steps) then full resolution; for 129–256 px: coarse → full-res random crops (two crop sizes);
  for larger targets: 128 → 256 → crops.
* **Densification**: `optimization/densification.py` — from step 80, every 40 (whole frame) or
  10 (crops) steps, add blobs sampled from the error map `|render − target|^1.5`, initialised with
  the colour already painted there and small opacity.
* **Snapshots**: `snapshot_steps` renders low-res previews (step 0 = pure noise, then early/mid/end).
* **Metrics**: PSNR, SSIM, L1 vs target, steps completed, blob count, loss first/last, history.

## 3. MCP tools (25 tools total)

| Tool | Purpose |
|---|---|
| `get_canvas_reference` | complete canvas DSL reference + workflow + tips |
| `paint_canvas(code, name)` | sandboxed canvas program → target PNG (`target_id`) |
| `paint_blobs(source_id, steps, n_initial, n_max, seed, max_seconds, quick)` | blob painting of a target/render → PNG + filmstrip + metrics |
| `generate_blobs(code, steps, n_initial, n_max, seed, max_seconds, quick, name)` | one call: canvas → target → blob painting; returns JSON + painting + filmstrip + target |
| `list_paintings(limit)` / `get_painting(painting_id)` | history and retrieval |

Existing 3D scene tools remain available (scene DSL, renderer, `refine_render`, …) — the blob
painter also accepts any `render_id` as `source_id`, so a 3D-rendered image can be re-painted as blobs.

## 4. Measured results (dev CPU: Pentium N6000, 2 cores / 4 threads, no AVX, 8 GB RAM)

| Test (canvas program) | Target | Steps | Blobs | Time | PSNR | SSIM | Loss first→last |
|---|---|---|---|---|---|---|---|
| `examples/canvas_programs/apple_2d.py` | 160×160 | 240 | 300 → 3 000 | 101.6 s | 30.24 dB | 0.855 | 0.382 → 0.044 |
| `examples/canvas_programs/sunset_mountains.py` | 192×128 | 220 | 300 → 2 800 | 87.4 s | 28.07 dB | 0.887 | 0.279 → 0.020 |
| `examples/canvas_programs/portrait_face.py` | 176×220 | 240 | 300 → 3 200 | 116.0 s | 29.46 dB | 0.894 | 0.273 → 0.030 |

Both were generated through the real MCP server (`scripts/run_blob_paint_tests.py`):
`get_canvas_reference` → `generate_blobs` returning JSON + 3 image blocks (painting, filmstrip,
target). Artefacts: `assets/examples/blob_apple_*.png`, `assets/examples/blob_sunset_*.png`, `assets/examples/blob_face_*.png`,
`docs/benchmarks/blob_painting_*_report.json`.

Smaller sanity run: 128×128 target, 200 steps, 300 → 2 500 blobs, 35.6 s, PSNR 47.89, SSIM 0.996
(procedural target).

## 5. Honest limits

* On this CPU-only machine the practical budget is ~128–192 px targets, 200–300 steps and a few
  thousand blobs (≈1–2 min per painting). The upstream demo uses 50 400 blobs over 3 540 steps at
  1200 px on an Apple-silicon GPU; the same code path scales there with `steps`, `n_initial`,
  `n_max` and target size.
* The blob painter learns the **target** given by the LLM's canvas; it does not invent content
  beyond it. The fidelity of the result is bounded by the quality of the LLM's canvas program
  (and by the optimisation budget).
* No photo, no diffusion model, no external image API is used.
