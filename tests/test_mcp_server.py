import asyncio
from mcp import Client
from app.mcp_server.finance_db import init_finops_db
from app.mcp_server.server import mcp


def test_mcp_lists_expected_tools() -> None:
    async def _run() -> None:
        async with Client(mcp) as client:
            tools_result = await client.list_tools()
            names = {tool.name for tool in tools_result.tools}
            assert names == {
                "get_database_schema",
                "run_finops_sql",
                "search_financial_filings",
            }

    asyncio.run(_run())


def test_mcp_sql_query_and_guardrail() -> None:
    init_finops_db()

    async def _run() -> None:
        async with Client(mcp) as client:
            # 1. Valid read-only aggregation query
            ok = await client.call_tool(
                "run_finops_sql",
                {
                    "sql": (
                        "SELECT quarter, ROUND(SUM(spend_usd) / 1000000.0, 2) AS total_musd "
                        "FROM cloud_spend_by_service GROUP BY quarter ORDER BY quarter"
                    )
                },
            )
            assert ok.is_error is not True
            assert ok.structured_content["row_count"] == 2
            assert ok.structured_content["rows"][0]["quarter"] == "2025-Q3"

            # 2. Destructive SQL must be blocked with an actionable ToolError
            blocked = await client.call_tool(
                "run_finops_sql",
                {"sql": "DROP TABLE quarterly_financials"},
            )
            assert blocked.is_error is True
            assert "read-only" in blocked.content[0].text.lower()

    asyncio.run(_run())


def test_mcp_hybrid_filing_search() -> None:
    async def _run() -> None:
        async with Client(mcp) as client:
            res = await client.call_tool(
                "search_financial_filings",
                {
                    "query": "How did the company reduce AI inference expenses?",
                    "top_k": 1,
                    "mode": "hybrid_rerank",
                },
            )
            assert res.is_error is not True
            hits = res.structured_content["hits"]
            assert len(hits) == 1
            assert hits[0]["page_number"] == 3

    asyncio.run(_run())