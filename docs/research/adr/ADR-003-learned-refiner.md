# ADR-003 — Small residual CNN trained from scratch as the learned prior

* **Status:** Accepted
* **Context:** Full generative training is infeasible here; mission still wants a from-scratch
  learned component and complete training infrastructure.
* **Decision:** Build complete training infrastructure (datasets, provenance manifest,
  checkpoints, resume, validation, export) and train a compact residual CNN on synthetic
  (degraded → clean) pairs produced by our own renderer. Use it as optional "neural polish"
  and inside the high-quality upscaler. No pretrained weights; random init only.
* **Consequences:** Measurable restoration gains, honest small-scale training; not a
  general-purpose generative model.
