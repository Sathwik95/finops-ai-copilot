import argparse
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from app.ingestion.pdf_parser import chunk_pages, extract_pages
from app.mcp_server.finance_db import (
    DEFAULT_DB_PATH,
    execute_read_only_query,
    get_schema_summary,
)
from app.retrieval.hybrid_retriever import HybridRetriever, RetrievalHit

# Never print to stdout in an MCP server (stdio transport uses stdout for JSON-RPC).
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("finops_mcp")

mcp = MCPServer("finops-ai-copilot", version="0.1.0")

_retriever: HybridRetriever | None = None
DEFAULT_SAMPLE_PDF = Path("data/meridian_10k_2025.pdf")


class SQLQueryResult(BaseModel):
    row_count: int
    truncated: bool
    rows: list[dict[str, Any]]


class FilingSearchResult(BaseModel):
    query: str
    mode: str
    latency_ms: float
    hits: list[RetrievalHit]


def _get_retriever() -> HybridRetriever:
    """Lazily initialize the hybrid retriever and seed the sample PDF if empty."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
        if not _retriever._chunk_lookup and DEFAULT_SAMPLE_PDF.exists():
            pages = extract_pages(DEFAULT_SAMPLE_PDF)
            chunks = chunk_pages(pages, chunk_size=500, overlap=100)
            _retriever.index_chunks(chunks)
            logger.info("Indexed %d chunks from %s", len(chunks), DEFAULT_SAMPLE_PDF)
    return _retriever


@mcp.tool()
def get_database_schema() -> dict[str, list[dict[str, str]]]:
    """Return available tables and columns in the FinOps SQLite database.

    Call this tool before writing SQL so column names and types are exact.
    """
    return get_schema_summary(DEFAULT_DB_PATH)


@mcp.tool()
def run_finops_sql(
    sql: Annotated[
        str,
        Field(description="Single read-only SELECT or WITH SQL query against the FinOps database."),
    ],
    max_rows: Annotated[
        int,
        Field(default=50, ge=1, le=200, description="Maximum rows to return (1-200)."),
    ] = 50,
) -> SQLQueryResult:
    """Execute a read-only SQL query against Meridian's FinOps database."""
    try:
        data = execute_read_only_query(sql, db_path=DEFAULT_DB_PATH, max_rows=max_rows)
    except ValueError as exc:
        raise ToolError(
            f"Query rejected by read-only guardrail: {exc} "
            "Rewrite as a single SELECT query using tables from get_database_schema."
        ) from None
    except sqlite3.OperationalError as exc:
        raise ToolError(
            f"SQL execution failed: {exc}. "
            "Call get_database_schema to verify exact table and column names."
        ) from None

    return SQLQueryResult(**data)


@mcp.tool()
def search_financial_filings(
    query: Annotated[
        str,
        Field(description="Natural-language or keyword question to search across indexed 10-K filings."),
    ],
    top_k: Annotated[
        int,
        Field(default=3, ge=1, le=10, description="Number of top document chunks to return."),
    ] = 3,
    mode: Annotated[
        Literal["dense", "bm25", "hybrid", "hybrid_rerank"],
        Field(default="hybrid_rerank", description="Retrieval strategy to execute."),
    ] = "hybrid_rerank",
) -> FilingSearchResult:
    """Search indexed SEC filings using two-stage hybrid retrieval and cross-encoder reranking."""
    if not query.strip():
        raise ToolError("Search query must not be empty.")
    res = _get_retriever().search(query=query, top_k=top_k, mode=mode)
    return FilingSearchResult(
        query=res.query,
        mode=res.mode,
        latency_ms=res.latency_ms,
        hits=res.hits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FinOps AI Copilot MCP server.")
    parser.add_argument(
        "--http",
        action="store_true",
        help="Serve over stateless Streamable HTTP on port 8000 (/mcp) instead of stdio.",
    )
    args = parser.parse_args()

    if args.http:
        logger.info("Starting MCP server on Streamable HTTP (/mcp)")
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()