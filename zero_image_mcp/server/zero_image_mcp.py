#!/usr/bin/env python3
"""Standalone launcher for the ZERO-IMAGE MCP server (stdio).

Usage:  python zero_image_mcp/server/zero_image_mcp.py
or after `pip install -e .`:  zero-image-mcp
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zero_image.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main()
