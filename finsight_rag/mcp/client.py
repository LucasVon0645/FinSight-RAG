from typing import Any
import json
from fastmcp import Client


class FinSightMCPClient:
    """Async wrapper over an MCP Streamable HTTP client session."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000/mcp") -> None:
        self.base_url = base_url

    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server."""
        async with Client(self.base_url) as client:
            tools = await client.list_tools()

        return [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.input_schema,
            }
            for t in tools
        ]

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        """Call a tool on the MCP server with the given arguments."""
        async with Client(self.base_url) as client:
            result = await client.call_tool(tool_name, arguments=arguments or {})

        if result.is_error:
            error_msg = (
                result.content[0].text
                if result.content
                else "Erro desconhecido na tool"
            )
            return json.dumps({"error": error_msg}, ensure_ascii=False)

        if result.data is not None:
            return json.dumps(result.data, ensure_ascii=False)

        if result.content and hasattr(result.content[0], "text"):
            return result.content[0].text

        return "{}"