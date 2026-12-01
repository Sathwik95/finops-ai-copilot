from pathlib import Path
import pymupdf

PAGES = [
    """MERIDIAN CLOUD SYSTEMS, INC. — FORM 10-K (FY2025)
ITEM 1. BUSINESS OVERVIEW & FINANCIAL HIGHLIGHTS

Meridian Cloud Systems provides enterprise data streaming, observability, and FinOps automation software.
For fiscal year ended December 31, 2025:
- Total Revenue: $1.42 billion (up 21.4% year-over-year from $1.17 billion in FY2024)
- Annual Recurring Revenue (ARR): $1.51 billion
- Gross Margin: 74.8% (compared to 72.1% in FY2024)
- Operating Income: $198.8 million (Operating Margin of 14.0%)
- Cloud Infrastructure Spend (AWS & Snowflake): $241.5 million, representing 17.0% of total revenue.
- Enterprise Customers (> $100K ARR): 2,140 customers, with Net Dollar Retention of 116%.""",
    """ITEM 1A. RISK FACTORS

1. Cloud Cost Escalation & GPU Supply (High Severity):
Our gross margins depend heavily on cloud compute and AI inference unit economics. Unplanned spikes in
LLM API usage or Snowflake warehouse compute could compress gross margins by 200 to 350 basis points.

2. Enterprise Sales Cycle & Regulatory Compliance (Medium Severity):
Financial services clients represent 38% of ARR. Evolving AI governance audits (SOC 2, EU AI Act, and
banking model-risk guidelines) have extended average enterprise procurement cycles from 90 to 135 days.

3. Data Security & Prompt Injection Exposure (High Severity):
As we deploy agentic customer workflows connected to internal SQL stores, unauthorized data exfiltration
or prompt-injection exploits could trigger contractual SLA penalties and reputational damage.""",
    """ITEM 7. MANAGEMENT'S DISCUSSION & ANALYSIS (MD&A) — Q4 2025 UPDATE

In Q4 2025, Meridian migrated 65% of high-volume document classification workloads from large frontier
models to lightweight tiered models with semantic caching, cutting AI inference spend by $6.4 million
annualized while holding extraction accuracy above 97.2%.

Free Cash Flow for FY2025 reached $264.0 million (18.6% FCF margin). Management projects FY2026 revenue
between $1.68 billion and $1.73 billion, prioritizing FinOps automation and multi-agent analytics."""
]


def main() -> None:
    out_path = Path("data/meridian_10k_2025.pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    doc.save(out_path)
    doc.close()
    print(f"Created {out_path} ({len(PAGES)} pages)")


if __name__ == "__main__":
    main()