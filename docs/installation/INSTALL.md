# Installation

## Requirements
- Python ≥ 3.11 (tested on 3.14.10)
- PyTorch ≥ 2.3 (CPU works; CUDA strongly recommended for training)
- numpy, pillow, opencv-python, `mcp>=2.0,<3` (MCP server), pytest + psutil (dev)
- Disk: ~1.1 GB for COCO val2017 + annotations; checkpoints are a few MB.

## Steps
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[mcp,dev]"
```

## Train from scratch
```bash
python scripts/prepare_coco.py --root datasets/coco
python scripts/train_ae.py --steps 1600 --batch 12 --out experiments/ae
python scripts/train_diffusion.py --steps 1800 --batch 16 --out experiments/ae
```
Resume any run with `--resume`. Logs: `experiments/ae/*_train_log.jsonl`; validation grids:
`experiments/ae/ae_val_*.png`, `diffusion_grid_*.png`; checkpoints: `ae.pt`,
`latent_stats.pt`, `tokenizer.json`, `diffusion.pt`.

## Verify
```bash
pytest tests/unit tests/integration -q
pytest tests/e2e -q
python scripts/generate.py "a red fox in a snowy forest" --quality draft --out outputs
```

## Claude Code MCP configuration
Copy `zero_image_mcp/configuration/claude_code_mcp.json` into your MCP config and fix the paths:
- `ZERO_IMAGE_MODEL_DIR` → folder with `ae.pt`, `latent_stats.pt`, `tokenizer.json`, `diffusion.pt`
- `ZERO_IMAGE_OUTPUT_DIR` → where generated images and `index.json` are stored
- `ZERO_IMAGE_ALLOWED_INPUT_DIRS` → directories from which `edit_image`/`upscale_image` may read files
  (`os.pathsep`-separated). Data URLs and asset ids are always accepted.

Or run the stdio server directly:
```bash
python zero_image_mcp/server/zero_image_mcp.py
```
