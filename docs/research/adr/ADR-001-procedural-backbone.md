# ADR-001 — Procedural scene synthesis as the semantic backbone

* **Status:** Accepted
* **Context:** No pretrained generators, no GPU, must cover many categories from text.
* **Decision:** A lexicon-driven text-to-scene compiler produces a typed `SceneSpec`; a
  compositional, seeded procedural synthesizer renders it as depth-ordered layers with shared
  palette, lighting and atmosphere models.
* **Consequences:** Broad category coverage on CPU; art quality depends on generator craft;
  photoreal humans/animals out of scope (stylised only). Generators are plug-ins keyed by
  object kind, never fixed full-image templates.
