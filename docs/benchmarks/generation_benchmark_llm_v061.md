# Generation benchmark — 10 acceptance prompts, LLM-authored scenes (v0.6.1)

Script: `scripts/run_generation_benchmark_llm.py` · raw data: `outputs/generation_benchmark_llm/report.json` ·
contact sheet: `outputs/generation_benchmark_llm/contact_sheet.png` · quality `draft`, 384×384, seed 0.

## What was measured

Each prompt is paired with a **visual program written by the connected LLM** (me) against the building
blocks of `zero_image.visual.field_library` (exposed to sandboxed programs as `fl`): `compose`, `sky_*`,
`light_*`, `camera_post`, `mountains`, `sea`, `boat`, `forest`, `city_night`, `castle`, `sports_car`,
`spaceship`, `library_interior`, `underwater_reef`, `anime_bust`, `dog_bust`. The portrait uses the
procedural anatomy system (`portrait=`). `quality_path` is `llm-program` (9) and `llm-portrait` (1).

| # | prompt | path | shapes | s | mean lum | edge density |
|---|---|---|---|---|---|---|
| 01 | portrait of a woman | llm-portrait | 187 | 6.7 | 0.176 | 0.030 |
| 02 | dog in a green forest | llm-program | 89 | 28.9 | 0.571 | 0.215 |
| 03 | fishing boat, rough ocean, sunset | llm-program | 23 | 19.8 | 0.437 | 0.085 |
| 04 | futuristic city at night | llm-program | 119 | 4.4 | 0.172 | 0.169 |
| 05 | red sports car at sunset | llm-program | 11 | 4.1 | 0.338 | 0.129 |
| 06 | grand library interior | llm-program | 76 | 3.8 | 0.145 | 0.185 |
| 07 | fantasy castle, stormy sky | llm-program | 19 | 7.5 | 0.225 | 0.221 |
| 08 | anime character portrait | llm-program | 18 | 3.3 | 0.525 | 0.137 |
| 09 | sci-fi spaceship near a planet | llm-program | 7 | 3.8 | 0.189 | 0.154 |
| 10 | tropical underwater reef | llm-program | 38 | 8.0 | 0.418 | 0.107 |

All 10 succeed (3.3–28.9 s, draft 384×384; the slow ones pay for quilted textures — bark, leaf, water —
generated on first use and cached).

## Honest comparison with the heuristic floor (`generation_benchmark_v061.md`)

- Heuristic path: 1–71 shapes, 0.8–1.8 s, edge density ≈ 0.029–0.035 (a flat gradient), 6/10 prompts
  collapse to 1–7 shapes and are not recognisable.
- LLM-authored path: 7–187 shapes, edge density 0.085–0.221 (3–7× the floor) because the scenes carry
  real structure: windows, books, fish, coral, fur fibers, quilted wood/stone/bark, a camera pass.

## Verdict (no invented scores)

- Every prompt renders something **identifiable in structure** (a castle has towers and roofs, a city
  has lit windows, the library has shelves of books, the reef has fish and coral, the dog has ears,
  eyes and fur fibers).
- **Still not photographs**: these are shaded 2D relief illustrations with photographic finishing
  (ACES, grain, CA, flare). No global illumination, no learned prior, no real skin/fur/water physics.
- Low mean luminance on portrait (0.18) and interior (0.15) = dark scenes; the interior especially needs
  brighter lamps.
- The heuristic compiler remains a safety net only. The quality of the output equals the quality of the
  scene the LLM writes, plus the engine's camera/fiber/texture layers.

No PSNR/SSIM (generation, not reconstruction). No quality percentage claimed.
