import os
from langchain_core.documents import Document
from langchain_core.tools import StructuredTool
from typing import List, Dict

def dedupe_docs(docs: List[Document]) -> List[Document]:
    """Deduplicate documents based on source and page number metadata."""
    seen = set()
    out = []
    for d in docs:
        meta = d.metadata or {}
        key = (meta.get("source", meta.get("file_path", "")), meta.get("page", meta.get("page_number", "")))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out

def format_sources(docs: List[Document]) -> str:
    blocks = []
    for d in docs:
        meta = d.metadata or {}
        src = meta.get("source", meta.get("file_path", "unknown"))
        src = os.path.basename(str(src))  # filename only
        page = meta.get("page", meta.get("page_number", ""))
        year = meta.get("year", "")

        blocks.append(
            f"{src} page={page} year={year}\n{d.page_content}"
        )
    return "\n\n---\n\n".join(blocks)

def extract_text_content(input: str | list[dict]) -> str:
    """Extract text content from a string or a list of message dicts."""
    if isinstance(input, str):
        return input
    elif isinstance(input, list):
        for msg in input:
            if msg.get("type") == "text":
                return msg.get("text", "")
    
    return ""

async def get_langchain_tools(mcp_client) -> list[StructuredTool]:
    mcp_tools = await mcp_client.list_tools()
    lc_tools = []

    for tool in mcp_tools:
        lc_tool = StructuredTool(
            name=tool["name"],
            description=tool["description"] or "",
            args_schema=tool["input_schema"],  # O LangChain/Gemini aceita o dict JSON Schema direto
        )
        lc_tools.append(lc_tool)

    return lc_tools
