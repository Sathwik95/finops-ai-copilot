from pathlib import Path

from app.ingestion.pdf_parser import DocumentChunk
from app.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_rewards_consensus() -> None:
    dense_ranks = ["doc_a", "doc_b", "doc_c"]
    bm25_ranks = ["doc_b", "doc_d", "doc_a"]
    fused = reciprocal_rank_fusion([dense_ranks, bm25_ranks], k=60)

    top_two = {doc_id for doc_id, _ in fused[:2]}
    assert top_two == {"doc_a", "doc_b"}
    assert fused[0][1] > fused[2][1]


def test_hybrid_retriever_upsert_and_modes(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="filing::p1::c0",
            source="filing.pdf",
            page_number=1,
            chunk_index=0,
            text="Total FY2025 revenue reached $1.42 billion with 74.8% gross margin.",
        ),
        DocumentChunk(
            chunk_id="filing::p2::c0",
            source="filing.pdf",
            page_number=2,
            chunk_index=0,
            text="SOC 2 and EU AI Act audits extended procurement timelines to 135 days.",
        ),
        DocumentChunk(
            chunk_id="filing::p3::c0",
            source="filing.pdf",
            page_number=3,
            chunk_index=0,
            text="Migrating workloads to tiered models with semantic caching saved $6.4 million.",
        ),
    ]

    retriever = HybridRetriever(persist_dir=tmp_path / "chroma_test", collection_name="test_col")
    assert retriever.index_chunks(chunks) == 3
    # Confirm upsert is idempotent (re-indexing does not duplicate records)
    assert retriever.index_chunks(chunks) == 3

    res_bm25 = retriever.search("SOC 2 procurement", top_k=1, mode="bm25")
    assert res_bm25.hits[0].chunk_id == "filing::p2::c0"

    res_hybrid = retriever.search("cutting inference spend", top_k=1, mode="hybrid")
    assert res_hybrid.hits[0].chunk_id == "filing::p3::c0"