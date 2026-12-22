# ZERO-IMAGE — Benchmarks & Evaluation

All numbers below were measured on the development machine. Nothing is estimated unless
labelled as an estimate.

## 1. Hardware (measured)

| Item | Value |
|---|---|
| CPU | Intel Pentium Silver N6000, 2 physical cores / 4 threads, 1.10 GHz, SSE4.2 only (no AVX) |
| RAM | 8.4 GB (≈1 GB free during experiments) |
| GPU | Intel UHD integrated, no CUDA |
| Disk | 256 GB NVMe, 7.6 GB free |
| Software | Python 3.14.10, PyTorch 2.16.0+cpu |

## 2. Micro-benchmarks (4 threads, fp32)

| Operation | Time | Notes |
|---|---|---|
| 512³ matmul | 16.5 ms | 16.2 GFLOPS |
| 1024³ matmul | 98.3 ms | 21.8 GFLOPS |
| bf16 512³ matmul | 1128 ms | emulated → unusable |
| SDPA self-attention b8·h4·seq64·d32 | 4.9 ms | |
| SDPA self-attention b8·h4·seq256·d32 | 66.4 ms | |
| Conv2d 32→32 3×3 64×64 b8 | 2631 ms | → CNN excluded |
| Conv2d same via unfold+matmul b8 | 230 ms | 11× faster |

### Differentiable Gaussian rasteriser (our implementation)

| Render | Splats | Points evaluated | forward | forward+backward |
|---|---|---|---|---|
| 64×64 | 512 | 0.32 M | 124 ms | 174 ms |
| 64×64 | 2048 | 1.28 M | 205 ms | 434 ms |
| 64×64 | 8192 | 5.14 M | 793 ms | 1903 ms |
| 256×256 | 512 | 4.07 M | 733 ms | 1441 ms |
| 256×256 | 2048 | 16.49 M | 3354 ms | 6203 ms |

(These were measured with the coarse buckets; finer buckets were adopted afterwards.)

## 3. Mode A — reference-guided reconstruction

Target: NASA public-domain portrait (`jsc2025e078605_alt`), 256×256, random initialisation
600 primitives → 2 500 primitives, 160 steps, sparse Adam, coarse→crop schedule.

| Metric | Value |
|---|---|
| Steps | 160 |
| Final primitives | 2 500 |
| PSNR vs target | **18.29 dB** |
| SSIM vs target | **0.566** |
| L1 | 0.079 |
| Wall time | 109.7 s (0.69 s/step) |

Rasteriser gradients were verified by finite differences (max relative error < 4 % on
well-conditioned parameters).

## 4. Training runs (from random initialisation)

### Gaussian-splat autoencoder (COCO val2017 subset, 5 000 images, 64×64)

- Model: patch splat codec (8×8 patch → 32-d latent → 4 splats) + global decode; 0.031 M params.
- Stage 1: local patch codec; Stage 2: global fine-tune through the full rasteriser.
- Checkpointed every 200 steps, resumable, validation grids saved.

| Step | Mode | Train L1 | Validation PSNR | Validation SSIM |
|---|---|---|---|---|
| 200 | patch | ~0.10 | 16.21 dB | 0.427 |
| 400 | patch | ~0.09 | 16.17 dB | 0.430 |
| 600 | patch | ~0.10 | 16.15 dB | 0.431 |
| 800 | global fine-tune | 0.081 | **18.67 dB** | **0.563** |

Training was stopped at checkpoint 800 (CPU budget). Checkpoint: `experiments/ae/ae.pt`.

### Latent diffusion (text encoder + latent DiT)

- Model: text encoder 0.48 M params + latent DiT 1.73 M params; latent 64 tokens × 32 dims.
- 450 steps, batch 8, lr 3e-4, cosine DDPM schedule, classifier-free dropout 0.1, EMA.
- Training MSE loss: 1.31 → 0.095 (last batches); 412 s wall time (0.92 s/step).
- Checkpoint: `experiments/ae/diffusion.pt` (step 450), tokenizer: `experiments/ae/tokenizer.json`.
- Sampling (DDIM 30 steps, guidance 1.5): 1.0–1.4 s; decode + rasterise: 20–35 ms.

**Measured diagnostic (important):** sampled latents vary with seed and prompt
(mean |Δz| ≈ 2.0 between prompts, ≈ 2.2 between seeds; latent std ≈ 1.7), but the 450-step
denoiser has not learned the data manifold: samples are close to noise and the text
conditioning is weak (cosine similarity between the conditioning vectors of two different
prompts ≈ 0.974). The text-to-image model is therefore **undertrained**: it produces
coarse, varied raster textures but does **not** yet follow prompt semantics.

## 5. Text-to-image generation — required prompt set

Images: `assets/examples/required_prompts_sheet.png` (2×5 comparison sheet), individual
assets under `outputs/required_prompts/images/`. Settings: 256×256, quality `fast`, seed 0,
DDIM 30, guidance 1.5. (One 512×512 `fast` generation was also measured: 66 s total, 64 s
refinement, 1 430 splats, PSNR 26.67 / SSIM 0.961 vs the upscaled coarse image.)

**Qualitative evaluation (honest):**

| Criterion | Finding |
|---|---|
| Raster images produced | yes — PNG 256×256, 8-bit RGB, varied colour content |
| Composition follows the prompt | **no / very weak** — the 10 outputs are nearly identical in global statistics (mean RGB ≈ (122,111,89), std ≈ 50.3, pairwise mean abs diff ≈ 1–2/255) |
| Recognisable objects | **no** — coarse abstract textures; faces, dogs, castles, etc. are not recognisable |
| Convincing textures | no — low edge density (0.002–0.004), smooth splat gradients |
| Coherent lighting | not applicable at this stage |
| Fine details | none beyond splat refinement sharpening of the coarse image |
| Still resembles a vector illustration | no — it is a learned raster/splat field, but it is abstract |

**Conclusion:** software implementation ✅, training infrastructure ✅, small-scale training ✅,
end-to-end text→raster generation ✅, semantic prompt adherence / photorealistic quality ❌
(undertrained model: 450 diffusion steps on 5 000 images at 64×64, CPU-only).

| # | Prompt | Status | Time | Splats | Refinement fidelity |
|---|---|---|---|---|---|
| 01_portrait | A photorealistic human portrait of a woman with natu | succeeded | 24.88 s | 1430 | PSNR vs upscale 26.21 / SSIM 0.9431 |
| 02_dog | A realistic dog standing in a green natural environm | succeeded | 33.67 s | 1430 | PSNR vs upscale 26.23 / SSIM 0.943 |
| 03_mountain | A cinematic mountain landscape at sunset with a lake | succeeded | 41.17 s | 1430 | PSNR vs upscale 26.19 / SSIM 0.9425 |
| 04_castle | A detailed medieval castle on a hill under a stormy  | succeeded | 45.59 s | 1430 | PSNR vs upscale 26.36 / SSIM 0.9434 |
| 05_city | A realistic futuristic city at night with neon light | succeeded | 54.85 s | 1430 | PSNR vs upscale 26.26 / SSIM 0.9435 |
| 06_watch | A product photograph of a metallic wristwatch on a d | succeeded | 50.56 s | 1430 | PSNR vs upscale 26.2 / SSIM 0.9427 |
| 07_spaceship | A detailed science-fiction spaceship flying near a p | succeeded | 49.93 s | 1430 | PSNR vs upscale 26.28 / SSIM 0.9429 |
| 08_forest_rain | A realistic forest during rainfall, mist and wet lea | succeeded | 43.3 s | 1430 | PSNR vs upscale 26.2 / SSIM 0.9424 |
| 09_anime | An anime character portrait with colorful hair and b | succeeded | 33.31 s | 1430 | PSNR vs upscale 26.13 / SSIM 0.9418 |
| 10_interior | A complex interior architectural scene, a grand libr | succeeded | 25.02 s | 1430 | PSNR vs upscale 26.13 / SSIM 0.9421 |

## 6. Honest interpretation

- The engine is a real, end-to-end learned text-to-image system (no reference image at
  inference, no pretrained weights, no external API).
- On this CPU-only machine, with 5 000 training images at 64×64 and ~1 000–1 500 training
  steps, the learned model only captures coarse colour/layout statistics. Refinement sharpens
  and textures the coarse image but cannot invent missing semantics.
- Photorealism is **not** achieved and is not claimed. See
  `docs/research/ARCHITECTURE_DECISION.md` §5 (Q6, Q8) for the compute/data needed.
