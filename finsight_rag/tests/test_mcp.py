import asyncio

from finsight_rag.mcp.client import FinSightMCPClient


def test_call_tool() -> None:
    client = FinSightMCPClient()
    result = asyncio.run(
        client.call_tool("get_company_financials", {"ticker": "AURX"})
    )

    assert result.is_error is False
    assert result.structured_content["ticker"] == "AURX"

if __name__ == "__main__":
    test_call_tool()