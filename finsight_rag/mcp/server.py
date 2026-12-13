import json
from importlib import resources as impresources
from pathlib import Path
from typing import Any
from mcp.server.mcpserver import MCPServer

from finsight_rag import config
from finsight_rag.sentiment.sentiment_analysis_service import SentimentAnalysisService
from finsight_rag.utils import resolve_project_path, load_yaml

mcp = MCPServer("finsight-mcp-server", description="FinSight RAG MCP Server for Financial Sentiment Analysis and Company Financials")

sentiment_cfg_path = impresources.files(config).joinpath("sentiment_analyser_config.yaml")
sentiment_cfg = load_yaml(sentiment_cfg_path)
sentiment_analysis_service = SentimentAnalysisService(sentiment_cfg)

DATA_PATH = Path(resolve_project_path("data/mcp/sample_financials.json"))

def _load_data() -> dict[str, Any]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _score_sentiment_batch(texts: list[str]) -> list[dict[str, Any]]:
    """
    Hook for your batch sentiment classifier (e.g., fine-tuned DistilBERT).
    Replace the heuristic below with your loaded DistilBERT batch inference pipeline.
    """
    results: list[dict[str, Any]] = []

    for text in texts:
        text_norm = text.lower()
        sentiment_result = sentiment_analysis_service.predict(text_norm)
        results.append({"text": text, "label": sentiment_result.get("label"), "score": sentiment_result.get("score")})
    return results


@mcp.tool()
def get_company_financials(ticker: str, period: str | None = None) -> dict[str, Any]:
    """Fetch simulated financial metrics for a company ticker and optional period (e.g., '2025-Q1')."""
    data = _load_data()
    company = data["companies"].get(ticker.upper())
    if not company:
        return {"error": f"Unknown ticker '{ticker}'", "available_tickers": list(data["companies"].keys())}

    periods = company["periods"]
    if period:
        metrics = periods.get(period)
        if not metrics:
            return {"error": f"Unknown period '{period}'", "available_periods": list(periods.keys())}
        return {"ticker": ticker.upper(), "name": company["name"], "period": period, "metrics": metrics}

    return {"ticker": ticker.upper(), "name": company["name"], "periods": periods}


@mcp.tool()
def compare_companies(tickers: list[str], period: str = "2025-Q1") -> dict[str, Any]:
    """Compare simulated financial metrics across multiple company tickers for a given period."""
    data = _load_data()
    comparison = []
    for t in tickers:
        company = data["companies"].get(t.upper())
        if not company:
            comparison.append({"ticker": t.upper(), "error": "Not found"})
            continue
        metrics = company["periods"].get(period)
        comparison.append({
            "ticker": t.upper(),
            "name": company["name"],
            "period": period,
            "metrics": metrics,
        })
    return {"period": period, "comparison": comparison}


@mcp.tool()
def batch_sentiment_analysis(ticker: str | None = None, texts: list[str] | None = None) -> dict[str, Any]:
    """Run batch financial sentiment analysis on company excerpts or a custom list of texts."""
    items: list[str] = list(texts or [])
    if ticker:
        company = _load_data()["companies"].get(ticker.upper())
        if company:
            items.extend(company.get("recent_excerpts", []))

    if not items:
        return {"error": "Provide either a valid ticker or a non-empty list of texts."}

    scored = _score_sentiment_batch(items)
    summary = {
        "positive": sum(1 for r in scored if r["label"] == "positive"),
        "neutral": sum(1 for r in scored if r["label"] == "neutral"),
        "negative": sum(1 for r in scored if r["label"] == "negative"),
        "total": len(scored),
    }
    return {"ticker": ticker.upper() if ticker else None, "summary": summary, "items": scored}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", stateless_http=True)