import time
from typing import Any

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from mcp import Client
from pydantic import BaseModel

from app.guardrails.safety import inspect_and_sanitize
from app.ingestion.extractor import estimate_cost
from app.mcp_server.server import mcp as finops_mcp_server
from app.retrieval.semantic_cache import SemanticCache

load_dotenv()

FAST_MODEL = "claude-haiku-5-5"
REASONING_MODEL = "claude-sonnet-5-5"

COMPLEX_QUERY_SIGNALS = (
    "compare",
    "versus",
    "vs",
    "trend",
    "analyze",
    "why",
    "explain",
    "cross-check",
    "correlate",
    "impact",
    "forecast",
    "breakdown",
)

SYSTEM_PROMPT = (
    "You are a senior FinOps & Financial AI Copilot. "
    "Use the available MCP tools to verify numbers from the FinOps SQL database "
    "and qualitative details from SEC 10-K filings before answering. "
    "Call get_database_schema before writing SQL queries. "
    "Cite specific quarters, table values, or filing page numbers for every factual claim. "
    "If the tools do not contain the answer, state that clearly without guessing."
)


class ToolTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    result_preview: str


class AgentResponse(BaseModel):
    answer: str
    model: str
    blocked: bool = False
    cache_hit: bool = False
    cache_similarity: float | None = None
    guardrail_flags: list[str] = []
    tool_traces: list[ToolTrace] = []
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


def select_model(query: str) -> str:
    """Route straightforward lookups to Haiku 5.5 and multi-step analysis to Sonnet 5.5."""
    lower = query.lower()
    if len(query.split()) > 18 or any(sig in lower for sig in COMPLEX_QUERY_SIGNALS):
        return REASONING_MODEL
    return FAST_MODEL


def _extract_mcp_text(call_result: Any) -> str:
    parts: list[str] = []
    for block in call_result.content or []:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))
    return "\n".join(parts) if parts else "{}"


def _extract_claude_text(content_blocks: list[Any]) -> str:
    texts = [
        getattr(block, "text", "")
        for block in content_blocks
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(t for t in texts if t).strip()


class FinOpsAgent:
    def __init__(
        self,
        anthropic_client: Any | None = None,
        cache: SemanticCache | None = None,
        mcp_server: Any = finops_mcp_server,
        max_steps: int = 5,
    ) -> None:
        self._client = anthropic_client
        self.cache = cache or SemanticCache()
        self.mcp_server = mcp_server
        self.max_steps = max_steps

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = AsyncAnthropic()
        return self._client

    async def run(self, query: str) -> AgentResponse:
        start = time.perf_counter()

        # 1. Security & PII Guardrails
        check = inspect_and_sanitize(query)
        if not check.allowed:
            return AgentResponse(
                answer=check.blocked_reason or "Request blocked by security policy.",
                model="guardrail",
                blocked=True,
                guardrail_flags=check.flags,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        clean_query = check.sanitized_text

        # 2. Semantic Cache Lookup
        cached = self.cache.get(clean_query)
        if cached is not None:
            payload, sim = cached
            return AgentResponse(
                answer=payload["answer"],
                model=payload["model"],
                cache_hit=True,
                cache_similarity=sim,
                guardrail_flags=check.flags,
                tool_traces=[ToolTrace(**t) for t in payload.get("tool_traces", [])],
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                estimated_cost_usd=0.0,
            )

        # 3. Model Routing + Bounded MCP Tool Loop
        model = select_model(clean_query)
        client = self._get_client()
        tool_traces: list[ToolTrace] = []
        total_in = 0
        total_out = 0
        final_answer = ""

        async with Client(self.mcp_server) as mcp_client:
            tools_result = await mcp_client.list_tools()
            claude_tools = [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.input_schema,
                }
                for tool in tools_result.tools
            ]

            messages: list[dict[str, Any]] = [{"role": "user", "content": clean_query}]

            for _ in range(self.max_steps):
                response = await client.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=SYSTEM_PROMPT,
                    tools=claude_tools,
                    messages=messages,
                )
                total_in += getattr(response.usage, "input_tokens", 0)
                total_out += getattr(response.usage, "output_tokens", 0)

                if response.stop_reason != "tool_use":
                    final_answer = _extract_claude_text(response.content)
                    break

                messages.append({"role": "assistant", "content": response.content})
                tool_results: list[dict[str, Any]] = []

                for block in response.content:
                    if getattr(block, "type", None) != "tool_use":
                        continue
                    call_res = await mcp_client.call_tool(block.name, block.input)
                    result_text = _extract_mcp_text(call_res)
                    is_err = bool(call_res.is_error)

                    tool_traces.append(
                        ToolTrace(
                            tool_name=block.name,
                            arguments=block.input,
                            is_error=is_err,
                            result_preview=result_text[:200],
                        )
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result_text,
                            "is_error": is_err,
                        }
                    )

                messages.append({"role": "user", "content": tool_results})

        if not final_answer:
            final_answer = "Reached maximum tool-execution steps before producing a final answer."

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        cost_usd = estimate_cost(model, total_in, total_out)

        # 4. Populate Semantic Cache for future paraphrased queries
        self.cache.set(
            clean_query,
            {
                "answer": final_answer,
                "model": model,
                "tool_traces": [t.model_dump() for t in tool_traces],
            },
        )

        return AgentResponse(
            answer=final_answer,
            model=model,
            guardrail_flags=check.flags,
            tool_traces=tool_traces,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_ms=latency_ms,
            estimated_cost_usd=cost_usd,
        )