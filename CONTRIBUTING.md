# Contributing to ZERO-IMAGE

Thanks for helping. A few rules keep the project honest and clean:

1. **No external image generators, no pretrained image-generation weights, no hosted inference.**
   Every pixel must come from ZERO-IMAGE's own differentiable rasteriser / trained models.
2. **No code copied from the upstream reference repository** (it has no licence). Re-implement
   ideas clean-room and document the inspiration.
3. **No procedural/SVG/template fallbacks** in the generation path. If a capability is missing,
   report an explicit error instead.
4. **Honest reporting**: never claim training or quality that was not measured. Record
   experiments in `EXPERIMENT_LOG.md`, decisions in `docs/research/adr/`.
5. Keep modules typed, documented and tested. Run `pytest tests/unit tests/integration` before a PR.
6. Datasets: only ingestion scripts and provenance manifests are committed; never commit images
   or weights trained on non-redistributable data.

Open an issue to discuss substantial changes (architecture, losses, training schedules) first.
