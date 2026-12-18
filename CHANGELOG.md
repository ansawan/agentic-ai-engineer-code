# Changelog

## v1.0.1 (January 2027)
- New `text_of()` helper in common/llm.py joins every text block of a reply, so code no longer breaks when a reply also holds thinking or tool blocks. Used in Chapters 24 and 29.

## v1.0 (January 2027)
- First release, matching the book's Version 1.0.
- Core requirements split from the optional PyTorch install (requirements-ml.txt).
- MCP server uses MCP Python SDK 2.x (`from mcp.server import MCPServer`).
