# ADR-004 — MCP server, async job manager and asset store

* **Status:** Accepted
* **Context:** Claude Code must generate images through MCP without blocking on long jobs.
* **Decision:** Use the official Python `mcp` SDK (v2.x `MCPServer`, stdio transport). Tools:
  `generate_image`, `edit_image`, `upscale_image`, `get_generation_status`,
  `cancel_generation`, `list_generated_images`, `get_engine_status`. Generation runs in a
  worker thread pool managed by a job manager (queue, progress, cancellation events,
  concurrency limit). Assets live under a configured output directory with generated IDs and
  path-traversal-safe lookup; no arbitrary filesystem access is exposed.
* **Consequences:** Non-blocking server, cancellable jobs, persistent JSON metadata index.
