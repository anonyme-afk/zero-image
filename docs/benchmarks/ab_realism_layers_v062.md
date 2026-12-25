# A/B — v0.6.2 realism layers (bump, subsurface wrap, DOF, light bleed)

Script: `scripts/ab_photorealism_layers.py` · raw: `outputs/ab_layers/ab_layers_report.json` ·
images `outputs/ab_layers/{bump,sss,dof,bleed}_{off,on}.png` · draft 160×160 (or 96×96 probes), same seed.

| layer | probe | metric | off | on | delta |
|---|---|---|---|---|---|
| bump mapping (wood tex, bump 2.5) | box panel | mean gradient | 0.0256 | 0.0406 | **×1.59** |
| subsurface wrap (`sss` 0.7) | skin-like ellipse | mean luminance | 0.3670 | 0.3828 | +4.3 % |
| | | p95 | 0.5974 | 0.6418 | +7.4 % |
| DOF from z-buffer (`camera.dof` 2.0, focus 0.15) | box over stone plane | background gradient | 0.0400 | 0.0285 | **×0.71** (blurred) |
| light bleed (`camera.bleed` 0.25) | lamp in dark room | mean luminance | 0.0103 | 0.0146 | **+42 %** |

## Honest reading

- **Bump** is the strongest new effect: the same quilted texture now tilts the normal, so light actually
  catches the grain (gradient +59 %).
- **SSS** adds a warm terminator (mean +4 %, highlights +7 %) — subtle, appropriate for skin.
- **DOF** is a single-blur-level approximation driven by the scene z-buffer (nearest/farthest shape
  normalised): background sharpness drops 29 %, foreground stays sharp.
- **Bleed** is a cheap fake GI: the blurred scene colour is added back into shadowed pixels (+42 % mean in
  a nearly black room with one lamp).
- None of these creates content: they change how light behaves on the geometry the LLM authored.
