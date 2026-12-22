# EXPERIMENT LOG

Chronological record of engineering experiments. Numbers are measured on the dev machine
(Pentium Silver N6000, 4 cores, 8 GB RAM, CPU-only, PyTorch 2.16.0+cpu) unless noted.

## 2026-12 — Environment probe
- `nvidia-smi` absent; `torch.cuda.is_available() == False`.
- CPU throughput: 512² matmul 6.5 ms; conv 3→16 @256² 233 ms.
- MCP SDK 2.4.0: FastMCP renamed to `MCPServer` (`mcp.server.mcpserver`).
- Reference repo `sirioberati/gradient-descent-for-a-face`: `license: null` → no code reuse.

## 2026-12 — Engine rebuild mandate: hardware audit & architecture decision
- Upstream cloned at research/upstream/gradient-descent-for-a-face @ ccabd0b863f5bec6edac05ef5138ea285cc0c90f.
  train_v2/train.py studied (rasteriser buckets, sparse Adam, 4-stage coarse-to-fine, densification,
  snapshots). Licence: none → clean-room re-implementation only.
- Hardware: 2 physical cores / 4 threads (Pentium N6000), SSE4.2 only (no AVX), 8.4 GB RAM
  (~1.0 GB available), no CUDA, 7.6 GB free disk.
- Benchmarks (4 threads, fp32): 512^3 matmul 16.5 ms (16.2 GFLOPS), 1024^3 98.3 ms (21.8 GFLOPS),
  bf16 512^3 1128 ms (emulated, unusable), SDPA b8h4 seq64 4.9 ms / seq256 66.4 ms,
  Conv2d 32→32 3×3 @64² b8 2631 ms (unfold+matmul 230 ms → 11× faster), b1 333 ms.
- Our rasteriser (clean-room): 64² N=512 fwd 124 ms / fwd+bwd 174 ms; 64² N=2048 205/434 ms;
  64² N=8192 793/1903 ms; 256² N=512 733/1441 ms; 256² N=2048 3354/6203 ms; 512² N=2048 timeout.
  → refinement must be crop-based at high resolution.
- Decision: Gaussian-Latent Diffusion (ADR-005), pixel DiT-64 as fallback.

## 2026-12 — Engine rebuild implementation & training
- Rasteriser gradients validated by finite differences; Mode A reconstruction 256x256: 160 steps,
  600→2500 splats, PSNR 18.29, SSIM 0.566, 110 s.
- v1 procedural engine moved to research/legacy_procedural/ (not imported).
- COCO val2017 subset ingested: 5000 images 64x64, 25014 captions; manifest saved.
- AE v1 (ViT patch encoder, global attention) failed: val PSNR stuck ~12 (collapsed to mean).
  Root cause found: batch tiling bug in render_splats_batch (tile index divided twice → items
  rendered shifted out of their tile) + patch-local scale units wrong + splats all anchored at
  patch centre. Fixed with local patch splat codec (patch-relative scales, 2x2 anchors).
- AE v2: patch codec stage L1 0.256→~0.09 (SSIM 0.75-0.81); global fine-tune at step 800:
  val PSNR 18.67, val SSIM 0.563 (checkpoint experiments/ae/ae.pt, step 800).
- Latent stats saved; diffusion training launched (text encoder + latent DiT, 1100 steps, b16).
- Diffusion run: 450 steps b8 lr3e-4, MSE 1.31→0.095, 412 s; checkpoint diffusion.pt step 450.
- MCP SDK 2.4: tools returning Image need `structured_output=False` (otherwise pydantic tries to
  serialise Image into structured content). Fixed; live stdio test: 9 tools listed, generate_image
  returns text JSON + image/png content block (82 KB b64), engine status available, list works.
- Generation test (draft, 256²): 1.1-1.4 s. Fast 512²: 66 s (refinement 64 s, 1430 splats).
- Required 10 prompts generated at 256² fast: all succeeded; outputs are coarse abstract raster
  textures, near-identical global statistics across prompts → text conditioning weak after 450
  diffusion steps (diagnosed: sampled latents vary, but denoiser barely learned the manifold;
  conditioning cosine similarity 0.974 between different prompts). Reported honestly in
  docs/benchmarks/BENCHMARKS.md.
- Full test suite: 25 passed (unit + integration + e2e).
