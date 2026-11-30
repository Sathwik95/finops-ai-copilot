import time
from pathlib import Path
from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.ingestion.pdf_parser import extract_pages

load_dotenv()

# USD per 1M tokens (Anthropic base rates for prompts <= 100K tokens)
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


class FinancialMetric(BaseModel):
    metric_name: str = Field(description="Metric name, e.g., Total Revenue, Gross Margin")
    value: str = Field(description="Exact reported value with unit, e.g., $1.42 billion or 74.8%")
    period: str = Field(description="Fiscal period, e.g., FY2025 or Q4 2025")
    source_page: int = Field(description="Page number where this metric appears")


class RiskFactor(BaseModel):
    category: str = Field(description="Risk domain, e.g., Cloud Cost, Regulatory, Security")
    summary: str = Field(description="Concise one-sentence risk summary")
    severity: str = Field(description="Reported severity: High, Medium, or Low")
    source_page: int = Field(description="Page number where this risk appears")


class FilingSummary(BaseModel):
    company_name: str
    fiscal_year: str
    executive_summary: str
    key_metrics: list[FinancialMetric]
    risk_factors: list[RiskFactor]


class CallTelemetry(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_MTOK.get(model, (0.10, 0.50))
    return round((input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate, 6)


def extract_filing_summary(
    pdf_path: str | Path,
    model: str = "claude-haiku-5-5",
) -> tuple[FilingSummary, CallTelemetry]:
    """Parse a financial PDF and extract a schema-validated summary using Claude."""
    pages = extract_pages(pdf_path)
    formatted_doc = "\n\n".join(
        f"--- PAGE {p.page_number} ---\n{p.text}" for p in pages
    )

    client = Anthropic()
    start = time.perf_counter()

    response = client.messages.parse(
        model=model,
        max_tokens=2048,
        system=(
            "You are a precision financial extraction engine. "
            "Extract ONLY facts explicitly stated in the provided filing pages. "
            "Never estimate or invent numbers, and always cite the exact source_page."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Extract the structured financial summary from this filing:\n\n{formatted_doc}",
            }
        ],
        output_format=FilingSummary,
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise RuntimeError(
            f"Structured extraction incomplete (stop_reason={response.stop_reason!r})"
        )

    telemetry = CallTelemetry(
        model=model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        latency_ms=latency_ms,
        estimated_cost_usd=estimate_cost(
            model, response.usage.input_tokens, response.usage.output_tokens
        ),
    )
    return response.parsed_output, telemetry


if __name__ == "__main__":
    summary, stats = extract_filing_summary("data/meridian_10k_2025.pdf")
    print(summary.model_dump_json(indent=2))
    print("\n--- FINOPS TELEMETRY ---")
    print(stats.model_dump_json(indent=2))