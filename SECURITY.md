# Security Policy

* The MCP server only reads/writes inside the configured `ZERO_IMAGE_OUTPUT_DIR` and only reads
  user-supplied input images from `ZERO_IMAGE_ALLOWED_INPUT_DIRS` (plus the working directory).
  Asset ids are validated against the store index; path traversal is rejected.
* Prompts and parameters are validated (length, control characters, ranges); unknown parameters
  raise errors.
* Do not expose the server's stdio transport to untrusted clients. Run it as a local subprocess.
* Report vulnerabilities privately to the maintainers; please include reproduction steps.
