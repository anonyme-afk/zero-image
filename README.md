# ZERO-IMAGE

**An independent, from-scratch text-to-image engine + MCP server.**
Prompt in → ZERO-IMAGE invents a raster image with its own models and its own differentiable
Gaussian rasteriser. No external image API, no pretrained image-generation weights, no SVG
templates.

> **Honest status (measured, see [`docs/benchmarks/BENCHMARKS.md`](docs/benchmarks/BENCHMARKS.md)).**
> * **Software:** complete — differentiable Gaussian rasteriser, Gaussian-splat autoencoder,
>   from-scratch text encoder + latent DiT, DDIM sampling, splat refinement, Mode A
>   reconstruction, job/asset layer, MCP server; 25 tests pass.
> * **Training:** real runs from random initialisation on a CPU-only machine
>   (2 cores / 4 threads, no AVX, 8 GB RAM, no GPU), COCO val2017 subset (5 000 images, 64×64):
>   autoencoder 800 steps (validation PSNR 18.67 dB / SSIM 0.563), latent diffusion 450 steps.
> * **Image generation:** validated end-to-end (prompt → new raster PNG through the MCP server).
>   **However the model is undertrained:** the 450-step denoiser produces coarse, varied raster
>   textures whose composition does **not** yet follow the prompt (the 10 required test prompts
>   yield near-identical global statistics; objects are not recognisable). This is a
>   compute/data-scale limitation, quantified in
>   [`docs/research/ARCHITECTURE_DECISION.md`](docs/research/ARCHITECTURE_DECISION.md) §5 (Q6/Q8).
>   Photorealistic quality is **not claimed**.

---

## Architecture — Gaussian-Latent Diffusion (GLD)

```
prompt ─► tokenizer (word + char-trigram hash for OOV)
       ─► text encoder (from scratch, 2 transformer blocks)
       ─► condition c
noise z_T ~ N(0,I) ─► DDIM sampling, latent DiT (64 tokens, 4 blocks, adaLN-Zero)
                   ─► latent grid z_0  (8×8 cells × 32 dims)
                   ─► splat decoder (learned, trained through the rasteriser)
                   ─► 256 Gaussian primitives (pos, σx, σy, rot, RGB, opacity)
                   ─► OUR differentiable Gaussian rasteriser  ─► 64×64 coarse raster
                   ─► SPLAT REFINEMENT (no reference image):
                        sparse Adam · coarse-to-fine · random crops · error-driven
                        densification · L1+SSIM+gradient objectives
                   ─► final raster PNG/JPEG/WebP
```

1. **Differentiable Gaussian rasteriser** (`src/zero_image/engine/rasterizer.py`) — clean-room
   PyTorch implementation: anisotropic Gaussians, normalised alpha accumulation
   (`cov = 1−exp(−Σw)`), size-bucketed local-patch `index_add` scatter (O(ΣP²), not O(N·H·W)),
   gradients to all 9 parameters per primitive, crop-window rendering.
2. **Representation learning** (`training/models.py`, `training/trainers.py`) — a
   **Gaussian-splat autoencoder**: a learned patch codec maps each 8×8 RGB patch → 32-d latent
   → 4 splats, rendered by our rasteriser; trained locally on patches then fine-tuned globally
   through the full rasteriser. The same decoder turns sampled latents into primitives.
3. **Text-conditioned generative model** — a **latent diffusion transformer** (DiT-style,
   adaLN-Zero conditioning) plus a from-scratch text encoder (word embeddings + character
   trigram hashing), trained with DDPM (cosine schedule, classifier-free guidance dropout) on
   `(caption → latent)` pairs; sampled with DDIM.
4. **Refinement** (`generation/refinement.py`) — the reference-inspired optimisation pipeline:
   primitives initialised from the coarse generated image, sparse Adam with per-blob step
   counts, coarse-to-fine schedule (whole frame → random crops), error-driven densification,
   L1 + SSIM + gradient/high-frequency objectives, sharpen detail targets.
5. **Mode A reconstruction** (`generation/reconstruction.py`) — reference-guided
   reconstruction from random primitives (validates the rasteriser/optimiser; not text-to-image).
6. **Product layer** — job manager (queue, progress, cancellation), asset store (id-indexed,
   path-safe), high-level API, and an MCP server built on the official Python MCP SDK v2.

### What was studied from the reference repository

[`sirioberati/gradient-descent-for-a-face`](https://github.com/sirioberati/gradient-descent-for-a-face)
@ `ccabd0b863f5bec6edac05ef5138ea285cc0c90f` (cloned under `research/upstream/` for study).
It declares **no licence**, so **no code was copied**: the techniques (bucketed patch rasteriser,
sparse Adam, coarse-to-fine crops, error-driven densification, snapshots/resume) were
re-implemented clean-room. Details: `docs/research/ARCHITECTURE_DECISION.md` §2.

---

## Installation

```bash
# Python 3.11+ ; CPU or CUDA torch
pip install -e ".[mcp,dev]"
# (or install requirements manually: torch numpy pillow opencv-python mcp>=2.0 pytest psutil)
```

### Train the models (from random initialisation)

```bash
# 1) dataset: COCO val2017 images + captions, preprocessed to 64x64
python scripts/prepare_coco.py --root datasets/coco        # downloads ~1.1 GB, writes manifest
# 2) Gaussian-splat autoencoder (patch codec stage + global fine-tune)
python scripts/train_ae.py --steps 1600 --batch 12 --out experiments/ae
# 3) tokenizer + text encoder + latent diffusion transformer
python scripts/train_diffusion.py --steps 1800 --batch 16 --out experiments/ae
```
Checkpoints (`ae.pt`, `latent_stats.pt`, `tokenizer.json`, `diffusion.pt`), logs
(`*_train_log.jsonl`), validation grids and summaries are written to `experiments/ae/`.
Training is resumable (`--resume`).

### Generate

```python
from zero_image.api import ZeroImageAPI
api = ZeroImageAPI(output_dir="outputs", experiment_dir="experiments/ae")
res = api.generate_image({"prompt": "a photorealistic medieval castle during a thunderstorm",
                          "width": 512, "height": 512, "quality": "balanced", "seed": 0})
print(res["status"], res["result"]["asset"]["path"])
```

```bash
python scripts/generate.py "a red fox in a snowy forest" --quality balanced --out outputs
```

### MCP server (Claude Code)

```bash
zero-image-mcp            # or: python zero_image_mcp/server/zero_image_mcp.py
```

`~/.claude.json` / `.mcp.json` (see `zero_image_mcp/configuration/claude_code_mcp.json`):

```json
{
  "mcpServers": {
    "zero-image": {
      "command": "python",
      "args": ["-m", "zero_image.mcp_server"],
      "env": {
        "ZERO_IMAGE_MODEL_DIR": "/abs/path/ZERO-IMAGE/experiments/ae",
        "ZERO_IMAGE_OUTPUT_DIR": "/abs/path/ZERO-IMAGE/outputs",
        "ZERO_IMAGE_ALLOWED_INPUT_DIRS": "/abs/path/to/your/images"
      }
    }
  }
}
```

Tools: `generate_image`, `edit_image`, `upscale_image`, `refine_image`, `reconstruct_image`,
`get_generation_status`, `cancel_generation`, `list_generated_images`, `get_engine_status`.
`generate_image` returns image content + JSON (asset id, path, URI, metadata); long jobs can be
polled with `wait=false` + `get_generation_status` and cancelled with `cancel_generation`.

**No fake fallback:** if the trained model files are missing, tools return an explicit error
and `get_engine_status` reports `available: false` with the missing files.

---

## Features

| Feature | Implementation |
|---|---|
| Text-to-image | learned latent diffusion → splat decoder → rasteriser → refinement |
| Quality tiers | `draft` (no refinement, coarse 64→up), `fast`, `balanced`, `high`, `ultra` (more refinement steps/splats) |
| Seed / dimensions / aspect ratio / format | validated; PNG, JPEG, WebP |
| Style guidance | appended to prompt conditioning |
| `negative_prompt` | **not supported** (explicit error, not silently ignored) |
| Image-to-image | photometric edits only (darker/night, warmer, cooler, B&W, sepia, vibrant, pastel, contrast, blur, sharpen, invert; optional mask). Semantic object edits are **not** available (explicit error). |
| Upscaling | splat-optimisation super-resolution (optimisation-based SR, not a relabelled resize); `draft` = Lanczos |
| Refinement | splat refinement optimiser |
| Reference reconstruction | Mode A from random primitives |
| Jobs | background queue, progress, cancellation, concurrency limit |
| Assets | id-indexed store, path-traversal safe, metadata |

## Repository layout

```
src/zero_image/
  engine/        rasterizer.py · gaussian_model.py · config.py · errors.py
  optimization/  adam_optimizer.py · losses.py · multiscale.py · densification.py
  generation/    text_to_image.py · reconstruction.py · refinement.py
  training/      dataset.py · tokenizer.py · models.py · trainers.py
  assets/ jobs/ api/ mcp_server.py
zero_image_mcp/  server launcher + Claude Code configuration examples
scripts/         prepare_coco.py · train_ae.py · train_diffusion.py · generate.py · inspect_image.py
tests/           unit · integration · e2e
experiments/ae/  checkpoints, logs, validation grids (not committed except small artefacts)
docs/            research (ARCHITECTURE_DECISION.md, ADRs) · benchmarks · installation · development
research/        upstream clone (git-ignored) · legacy_procedural/ (retired v1 engine, not imported)
```

## Documentation

* [Architecture decision (candidate comparison, 8 critical questions, hardware audit)](docs/research/ARCHITECTURE_DECISION.md)
* [ADRs](docs/research/adr/) — ADR-005 Gaussian-Latent Diffusion
* [Benchmarks & evaluation](docs/benchmarks/BENCHMARKS.md)
* [Installation](docs/installation/INSTALL.md) · [Development](docs/development/DEVELOPMENT.md)
* [Dataset provenance](datasets/PROVENANCE.md)

## Hardware

Measured development machine: Intel Pentium Silver N6000 (2 cores / 4 threads, SSE4.2 only,
no AVX), 8 GB RAM (~1 GB free), no CUDA, 7.6 GB free disk. On this machine: full pipeline
runs; generation `draft` ≈ seconds, `balanced` ≈ 1–3 min. A CUDA GPU is strongly recommended
for anything beyond small-scale validation; the rasteriser and models are device-agnostic
PyTorch (`device="cuda"`).

## Tests

```bash
pytest tests/unit tests/integration -q      # fast
pytest tests/e2e -q                         # MCP stdio server discovery/status
```

## Licence

MIT (see `LICENSE`). Dataset: COCO captions CC BY 4.0, images under per-image Flickr CC
licences (not redistributed here). Upstream reference: no licence → clean-room only.
