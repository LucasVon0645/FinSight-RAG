import json
import argparse
from importlib import resources as impresources
from pathlib import Path
from typing import Any, Annotated
from pydantic import Field
import pandas as pd
from mcp.server.mcpserver import MCPServer

from finsight_rag import config
from finsight_rag.sentiment.sentiment_analysis_service import SentimentAnalysisService
from finsight_rag.artifacts.artifacts_service import ArtifactsService
from finsight_rag.utils import resolve_project_path, load_yaml

mcp = MCPServer("finsight-mcp-server", description="FinSight RAG MCP Server for Financial Sentiment Analysis and Company Financials")

artifacts_service = ArtifactsService()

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

def _infer_schema(df: pd.DataFrame) -> dict[str, str]:
    """Map pandas dtypes to compact logical types for the LLM."""
    schema: dict[str, str] = {}
    for col, dtype in df.dtypes.items():
        if pd.api.types.is_numeric_dtype(dtype):
            schema[col] = "number"
        else:
            schema[col] = "string"
    return schema

def list_available_tickers() -> dict[str, str]:
    """
    Return a {ticker: company_name} map of valid tickers in the dataset.

    Use this first whenever the user mentions a company name without a ticker
    (e.g., "Apple" -> "AAPL") or asks which tickers exist. Do not call this if
    valid tickers are already known from the conversation or prior tool output.
    """
    data = _load_data()

    tickers = {ticker: info["name"] for ticker, info in data["companies"].items()}

    return tickers


@mcp.tool()
def get_company_financials(
    ticker: Annotated[
        str,
        Field(description="Valid ticker symbol (e.g., 'AAPL', 'PETR4'). Call list_available_tickers first if unsure."),
    ],
    period: Annotated[
        str | None,
        Field(
            default=None,
            description="Optional single quarter in 'YYYY-QN' format (e.g., '2025-Q1'). Omit to return all available periods as JSON.",
        ),
    ] = None,
) -> dict[str, Any]:
    """Fetch JSON financial metrics for one company (single quarter or all periods).

    Use for quick point lookups or short text answers. For plots, multi-period
    trends, CSV downloads, or pandas/matplotlib analysis via `run_code`, prefer
    `export_financials_csv` instead.
    """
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
def compare_companies(
    tickers: Annotated[
        list[str],
        Field(min_length=1, description="Ticker symbols to compare in a single quarter (e.g., ['AAPL', 'MSFT'])."),
    ],
    period: Annotated[
        str,
        Field(description="Single reporting period in 'YYYY-QN' format for the snapshot (default: '2025-Q1')."),
    ] = "2025-Q1",
) -> dict[str, Any]:
    """Compare a single-period JSON snapshot of metrics across multiple tickers.

    Does NOT return time-series histories across quarters. For multi-quarter
    comparisons, ratios, or charts, call `export_financials_csv` and then `run_code`.
    """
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
@mcp.tool()
def batch_sentiment_analysis(
    ticker: Annotated[
        str | None,
        Field(
            default=None,
            description="Optional ticker to pull stored excerpts from (e.g., 'AAPL', 'PETR4').",
        ),
    ],
    texts: Annotated[
        list[str] | None,
        Field(
            default=None,
            description="Optional custom texts to score. Provide `ticker`, `texts`, or both.",
        ),
    ] = None,
) -> dict[str, Any]:
    """Score sentiment (positive/neutral/negative) on stored excerpts or custom texts.

    Use only for qualitative/text sentiment questions, not for revenue, EBITDA,
    leverage metrics, or numeric plotting.
    """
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


@mcp.tool()
def export_financials_csv(
    tickers: Annotated[
        list[str],
        Field(
            min_length=1,
            description="Non-empty list of tickers to export across all available periods (e.g., ['AAPL']).",
        ),
    ],
) -> dict[str, Any]:
    """Export all available periods of financial rows into a CSV artifact for `run_code`.

    Preferred tool whenever the user asks for charts/plots, time-series filtering
    (e.g., 2024-Q3 to 2025-Q1), aggregations, or downloadable tables. Returns
    `artifact_id` (pass this to `run_code` reading `data.csv`), `schema`, and
    `row_count`; does not filter periods server-side, so filter dates inside `run_code`.
    """
    
    data = _load_data()["companies"]
    artifact_id, run_dir = artifacts_service.create_run_dir()
    csv_path = run_dir / "data.csv"
    
    rows: list[dict[str, Any]] = []
    for raw_ticker in tickers:
        ticker = raw_ticker.upper()
        company = data.get(ticker)
        if not company:
            continue
        for period, metrics in company["periods"].items():
            rows.append(
                {
                    "ticker": ticker,
                    "company": company["name"],
                    "sector": company["sector"],
                    "period": period,
                    **metrics,
                }
            )

    if not rows:
        return {"error": "No matching tickers found for export."}
    
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    
    return {
        "artifact_id": artifact_id,
        "filename": "data.csv",
        "url": str(csv_path),
        "schema": _infer_schema(df),
        "row_count": len(df),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the MCP server."""
    parser = argparse.ArgumentParser(description="Run FinSight RAG MCP Server.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind the MCP server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port to bind the MCP server (default: 8001).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mcp.run(transport="streamable-http", stateless_http=True, host=args.host, port=args.port)