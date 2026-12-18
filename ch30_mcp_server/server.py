"""Chapter 30: a small MCP server. Run: python ch30_mcp_server/server.py   (stdio)
Connect in Claude Code:  claude mcp add notes -- python /full/path/ch30_mcp_server/server.py
Inspect it:              mcp dev ch30_mcp_server/server.py"""
from mcp.server.mcpserver import MCPServer      # MCP Python SDK 2.x (was FastMCP in 1.x)

mcp = MCPServer("notes")
NOTES: dict[str, str] = {}


@mcp.tool()
def add_note(title: str, text: str) -> str:
    """Save a note under a title."""
    NOTES[title] = text
    return f"Saved note '{title}'."


@mcp.tool()
def search_notes(query: str) -> list[str]:
    """Return titles of notes containing the query text."""
    return [t for t, x in NOTES.items() if query.lower() in (t + x).lower()]


@mcp.resource("notes://{title}")
def read_note(title: str) -> str:
    """Read one note by title."""
    return NOTES.get(title, "Not found")


if __name__ == "__main__":
    mcp.run()
