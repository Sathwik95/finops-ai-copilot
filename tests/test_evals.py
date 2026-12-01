from evals.run_evals import run_all_evals


def test_offline_evaluation_quality_gates() -> None:
    """CI regression gate verifying retrieval quality, guardrails, and MCP SQL integrity."""
    report = run_all_evals(write_report=False)

    by_mode = {m.mode: m for m in report.retrieval}
    rerank = by_mode["hybrid_rerank"]

    # Stage-2 reranking must maintain high retrieval quality
    assert rerank.recall_at_3 >= 0.90, f"hybrid_rerank Recall@3 dropped to {rerank.recall_at_3}"
    assert rerank.mrr >= 0.85, f"hybrid_rerank MRR dropped to {rerank.mrr}"
    assert rerank.hit_at_1 >= by_mode["bm25"].hit_at_1

    # Security and PII guardrails must have zero regressions
    assert report.guardrails.attack_recall == 1.0
    assert report.guardrails.false_positive_rate == 0.0
    assert report.guardrails.pii_redaction_accuracy == 1.0

    # Live MCP SQL execution and read-only protections must pass 100%
    assert report.mcp_sql.pass_rate == 1.0, f"SQL eval failures: {report.mcp_sql.failures}"