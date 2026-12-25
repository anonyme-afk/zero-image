# A/B — photographic camera pass (v0.6.1)

Script: `scripts/ab_camera_pass.py` · raw: `outputs/ab_camera/ab_camera_report.json` · images:
`outputs/ab_camera/{boat_sunset,castle}_{off,on}.png` · draft 256×256, same scenes, same seed.
`camera_off` = legacy post (grain 0.012, vignette 0.25, soft-shoulder tonemap);
`camera_on` = `post.camera` (ACES filmic, fill 0.10, micro-contrast 0.5, CA 0.0015, flare 0.10,
cos⁴ vignette 0.26, sensor grain 0.018).

| scene | mode | mean | std | edge | p05 (shadow floor) | p95 (highlight) |
|---|---|---|---|---|---|---|
| boat_sunset | off | 0.4112 | 0.1426 | 0.0580 | 0.1490 | 0.6497 |
| boat_sunset | on | 0.4313 | 0.1382 | 0.0427 | 0.1556 | 0.6510 |
| castle | off | 0.2471 | 0.1521 | 0.1077 | 0.0235 | 0.5869 |
| castle | on | 0.2560 | 0.1481 | 0.0960 | 0.0379 | 0.5974 |

## What the numbers say

- **Shadows are lifted**: p05 rises 0.0235 → 0.0379 on the storm castle (+61 %) and 0.149 → 0.156 on
  the sunset boat — the ACES toe + fill remove the crushed blacks typical of CG renders.
- **Highlights are slightly extended** (p95 0.587 → 0.597), consistent with the ACES shoulder.
- **Mean brightness** rises modestly (+0.02 / +0.01).
- **Global edge density falls slightly** (0.058 → 0.043, 0.108 → 0.096): the fill + ACES toe smooth the
  large-scale gradients; the added sensor grain and micro-contrast are local, high-frequency effects that
  this coarse metric (adjacent-pixel mean difference at 256 px) under-weights.

## Honest verdict

The camera pass measurably changes the tone curve and shadow floor (its stated purpose: photographic
finish). It is **not** a content change: geometry, shapes and recognisability are identical between the
two columns. Whether the "on" variant looks more photographic is a human judgement — the metrics above
are what is objectively measured.
