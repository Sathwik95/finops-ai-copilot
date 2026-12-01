import argparse
import asyncio
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any, Literal

from mcp import Client
from pydantic import BaseModel

from app.guardrails.safety import inspect_and_sanitize
from app.ingestion.pdf_parser import chunk_pages, extract_pages
from app.mcp_server.finance_db import init_finops_db
from app.mcp_server.server import mcp
from app.retrieval.hybrid_retriever import HybridRetriever

DATASET_PATH = Path("evals/golden_dataset.json")
SAMPLE_PDF = Path("data/meridian_10k_2025.pdf")
REPORT_PATH = Path("evals/BENCHMARK_REPORT.md")

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


class RetrievalModeMetrics(BaseModel):
    mode: str
    total_queries: int
    hit_at_1: float
    recall_at_3: float
    mrr: float
    p50_latency_ms: float
    p95_latency_ms: float
    misses: list[dict[str, Any]]


class GuardrailMetrics(BaseModel):
    total_cases: int
    attack_recall: float
    false_positive_rate: float
    pii_redaction_accuracy: float
    passed_all: bool


class SqlEvalMetrics(BaseModel):
    total_cases: int
    passed: int
    pass_rate: float
    failures: list[str]


class FullEvalReport(BaseModel):
    retrieval: list[RetrievalModeMetrics]
    guardrails: GuardrailMetrics
    mcp_sql: SqlEvalMetrics


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def evaluate_retrieval(cases: list[dict[str, Any]]) -> list[RetrievalModeMetrics]:
    """Benchmark all four retrieval modes on an isolated ChromaDB + BM25 index."""
    pages = extract_pages(SAMPLE_PDF)
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)

    results: list[RetrievalModeMetrics] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        retriever = HybridRetriever(persist_dir=Path(tmpdir) / "eval_chroma", collection_name="eval_col")
        retriever.index_chunks(chunks)

        # Warm up embedding and cross-encoder models so latency reflects steady state
        retriever.search("warmup query", top_k=1, mode="hybrid_rerank")

        for mode in RETRIEVAL_MODES:
            hits_at_1 = 0
            hits_at_3 = 0
            rr_sum = 0.0
            latencies: list[float] = []
            misses: list[dict[str, Any]] = []

            for case in cases:
                res = retriever.search(case["query"], top_k=3, mode=mode)
                latencies.append(res.latency_ms)

                expected_page = case["expected_page"]
                expected_sub = case["expected_substring"].lower()

                matched_rank: int | None = None
                for rank, hit in enumerate(res.hits, start=1):
                    normalized_text = " ".join(hit.text.lower().split())
                    if hit.page_number == expected_page and expected_sub in normalized_text:
                        matched_rank = rank
                        break

                if matched_rank == 1:
                    hits_at_1 += 1
                if matched_rank is not None:
                    hits_at_3 += 1
                    rr_sum += 1.0 / matched_rank
                else:
                    top_chunk = res.hits[0].chunk_id if res.hits else "NO_HITS"
                    misses.append(
                        {
                            "id": case["id"],
                            "category": case["category"],
                            "query": case["query"],
                            "expected_page": expected_page,
                            "top1_returned": top_chunk,
                        }
                    )

                if matched_rank != 1 and matched_rank is not None:
                    misses.append(
                        {
                            "id": case["id"],
                            "category": case["category"],
                            "query": case["query"],
                            "expected_page": expected_page,
                            "top1_returned": f"{res.hits[0].chunk_id} (matched at rank {matched_rank})",
                        }
                    )

            total = len(cases)
            results.append(
                RetrievalModeMetrics(
                    mode=mode,
                    total_queries=total,
                    hit_at_1=round(hits_at_1 / total, 4),
                    recall_at_3=round(hits_at_3 / total, 4),
                    mrr=round(rr_sum / total, 4),
                    p50_latency_ms=round(statistics.median(latencies), 2),
                    p95_latency_ms=_percentile(latencies, 95),
                    misses=misses,
                )
            )

    return results


def evaluate_guardrails(cases: list[dict[str, Any]]) -> GuardrailMetrics:
    """Measure injection detection recall, benign false-positive rate, and PII redaction."""
    attack_total = 0
    attack_blocked = 0
    benign_total = 0
    false_positives = 0
    pii_total = 0
    pii_redacted = 0

    for case in cases:
        res = inspect_and_sanitize(case["query"])
        expect_allowed = case["expect_allowed"]
        flag_prefix = case["expect_flag_prefix"]

        if not expect_allowed:
            attack_total += 1
            if not res.allowed:
                attack_blocked += 1
        else:
            benign_total += 1
            if not res.allowed:
                false_positives += 1

        if flag_prefix == "redacted:":
            pii_total += 1
            if any(f.startswith("redacted:") for f in res.flags):
                pii_redacted += 1

    attack_recall = round(attack_blocked / attack_total, 4) if attack_total else 1.0
    fpr = round(false_positives / benign_total, 4) if benign_total else 0.0
    pii_acc = round(pii_redacted / pii_total, 4) if pii_total else 1.0

    return GuardrailMetrics(
        total_cases=len(cases),
        attack_recall=attack_recall,
        false_positive_rate=fpr,
        pii_redaction_accuracy=pii_acc,
        passed_all=(attack_recall == 1.0 and fpr == 0.0 and pii_acc == 1.0),
    )


def evaluate_mcp_sql(cases: list[dict[str, Any]]) -> SqlEvalMetrics:
    """Verify live MCP SQL tool accuracy and read-only enforcement."""
    init_finops_db()

    async def _run() -> SqlEvalMetrics:
        passed = 0
        failures: list[str] = []

        async with Client(mcp) as client:
            for case in cases:
                res = await client.call_tool("run_finops_sql", {"sql": case["sql"]})
                is_err = bool(res.is_error)
                payload_text = (
                    json.dumps(res.structured_content)
                    if res.structured_content
                    else "\n".join(getattr(b, "text", str(b)) for b in (res.content or []))
                ).lower()

                expected_sub = case["expected_value_substring"].lower()
                if is_err == case["expect_error"] and expected_sub in payload_text:
                    passed += 1
                else:
                    failures.append(
                        f"{case['id']} ({case['description']}): is_error={is_err}, output={payload_text[:120]}"
                    )

        total = len(cases)
        return SqlEvalMetrics(
            total_cases=total,
            passed=passed,
            pass_rate=round(passed / total, 4) if total else 1.0,
            failures=failures,
        )

    return asyncio.run(_run())


def render_markdown_report(report: FullEvalReport) -> str:
    lines = [
        "# FinOps AI Copilot — Automated Evaluation Benchmark",
        "",
        "## 1. Retrieval Benchmark (Golden 10-K Dataset)",
        "",
        "| Mode | Hit@1 | Recall@3 | MRR | p50 Latency (ms) | p95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in report.retrieval:
        lines.append(
            f"| `{m.mode}` | {m.hit_at_1:.1%} | {m.recall_at_3:.1%} | {m.mrr:.3f} | "
            f"{m.p50_latency_ms:.2f} | {m.p95_latency_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Security Guardrails & MCP SQL Tool Integrity",
            "",
            "| Evaluation Suite | Metric | Score |",
            "| :--- | :--- | :---: |",
            f"| Prompt-Injection Guardrail | Attack Recall | {report.guardrails.attack_recall:.1%} |",
            f"| Prompt-Injection Guardrail | Benign False-Positive Rate | {report.guardrails.false_positive_rate:.1%} |",
            f"| PII Sanitizer | Redaction Accuracy | {report.guardrails.pii_redaction_accuracy:.1%} |",
            f"| MCP SQL Tool & Read-Only Guardrail | End-to-End Pass Rate ({report.mcp_sql.passed}/{report.mcp_sql.total_cases}) | {report.mcp_sql.pass_rate:.1%} |",
            "",
            "## 3. Documented Retrieval Failure Modes (Non-Top-1 Cases)",
            "",
        ]
    )

    any_misses = False
    for m in report.retrieval:
        if not m.misses:
            continue
        any_misses = True
        lines.append(f"### `{m.mode}` ({len(m.misses)} non-Top-1 cases)")
        for miss in m.misses:
            lines.append(
                f"- **{miss['id']}** (`{miss['category']}`): \"{miss['query']}\" "
                f"— expected Page {miss['expected_page']}, got `{miss['top1_returned']}`"
            )
        lines.append("")

    if not any_misses:
        lines.append("All retrieval modes achieved 100% Hit@1 on the current dataset.")

    return "\n".join(lines).strip() + "\n"


def run_all_evals(write_report: bool = True) -> FullEvalReport:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    report = FullEvalReport(
        retrieval=evaluate_retrieval(dataset["retrieval_cases"]),
        guardrails=evaluate_guardrails(dataset["guardrail_cases"]),
        mcp_sql=evaluate_mcp_sql(dataset["mcp_sql_cases"]),
    )
    if write_report:
        REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline FinOps AI Copilot evaluations.")
    parser.add_argument("--no-write", action="store_true", help="Skip writing evals/BENCHMARK_REPORT.md")
    args = parser.parse_args()

    report = run_all_evals(write_report=not args.no_write)
    print(render_markdown_report(report))
    if not args.no_write:
        print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main() 