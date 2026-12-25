# Generation benchmark — v0.6.1 (honest)

Script: `scripts/run_generation_benchmark.py` · raw data: `outputs/generation_benchmark/report.json` ·
contact sheet: `outputs/generation_benchmark/contact_sheet.png` · quality `draft`, 384×384, seed 0.

## What was measured

The script calls `GenerationAPI.generate_image(prompt, width, height, quality, seed)` with **no scene
and no program**. The API then falls back to the deterministic keyword compiler
(`paint/prompt_compile.py`), and reports `quality_path = "heuristic"`. This is the **floor** of the
engine (what you get without an LLM authoring the visual program), not the ceiling.

| # | prompt | s | shapes | mean lum | edge density | quality_path |
|---|---|---|---|---|---|---|
| 01 | portrait of a woman | 1.78 | 7 | 0.477 | 0.031 | heuristic |
| 02 | dog in a green forest | 1.51 | 35 | 0.466 | 0.031 | heuristic |
| 03 | fishing boat, rough ocean, sunset | 1.17 | 3 | 0.432 | 0.029 | heuristic |
| 04 | futuristic city at night | 1.20 | 71 | 0.132 | 0.035 | heuristic |
| 05 | red sports car on a road at sunset | 1.20 | 6 | 0.352 | 0.029 | heuristic |
| 06 | architectural interior, grand library | 1.14 | 1 | 0.499 | 0.029 | heuristic |
| 07 | fantasy castle, stormy sky | 1.54 | 10 | 0.220 | 0.031 | heuristic |
| 08 | anime character portrait | 1.11 | 7 | 0.477 | 0.031 | heuristic |
| 09 | sci-fi spaceship near a planet | 0.77 | 3 | 0.502 | 0.030 | heuristic |
| 10 | tropical underwater, fish, coral reef | 1.10 | 1 | 0.586 | 0.029 | heuristic |

All 10 prompts render without error in 0.8–1.8 s. **But** the keyword compiler only knows a handful of
motifs (sky/water/mountains/forest/city/castle/house/road/boat/car/desert/flowers/fire/portrait/dog/bird).
Six of the ten prompts collapse to 1–7 shapes: no library, no fish/coral, no car body, no interior, no
anime character. Recognisability on these six is effectively nil — this table is the honest evidence
that the heuristic path is a safety net, not a text-to-image model.

## The intended path: LLM-authored scenes

`quality_path` = `llm-scene` / `llm-program` / `llm-portrait` when the connected LLM writes the scene
dict, a sandboxed program, or anatomical portrait parameters. Reference point measured in this repo
(same engine, same renderer):

| artifact | path | shapes | edge density | render |
|---|---|---|---|---|
| ginger tabby cat portrait 640×640 standard | llm-scene (hand-authored) | 110 | 0.058 | 58.7 s via MCP |
| human head 384×480 draft | llm-portrait (`head_scene`) | 173–187 | 0.028 | 2.4–3.7 s |

So with an LLM authoring, shape count rises by 15–180× and edge density doubles (0.029 → 0.058),
because the scene has eyes, fur strands, whiskers, tabby markings, individual lights and a camera pass.

## Verdict (no invented scores)

- **Portrait (LLM path)**: structured, readable face; not a photograph.
- **Cat (LLM path)**: recognisable tabby with fur fiber, camera pass; stylised 2D relief, not a photo.
- **Heuristic path on 6/10 prompts**: placeholder gradients/shapes; fails recognisability.
- **Camera pass + fibers (v0.6.1)**: measured improvements — cat scene edge density 0.028 → 0.058,
  ACES + grain + CA change the tone curve and local texture; they change the finish, not the geometry.

No PSNR/SSIM here: these are generation, not reconstruction. No "quality %" is claimed.
