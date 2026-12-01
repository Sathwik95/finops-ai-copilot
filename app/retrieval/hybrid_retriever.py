import re
import time
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.ingestion.pdf_parser import DocumentChunk, chunk_pages, extract_pages

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RetrievalHit(BaseModel):
    chunk_id: str
    source: str
    page_number: int
    text: str
    score: float
    retrieval_mode: str


class RetrievalResponse(BaseModel):
    query: str
    mode: str
    latency_ms: float
    hits: list[RetrievalHit]


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by BM25 indexing and querying."""
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists into a single ranking using RRF."""
    fused_scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, doc_id in enumerate(ranked_ids, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        persist_dir: str | Path = "chroma_db",
        collection_name: str = "financial_filings",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self._embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._reranker: CrossEncoder | None = None
        self._chunk_lookup: dict[str, DocumentChunk] = {}
        self._bm25_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._sync_bm25_from_store()

    def _sync_bm25_from_store(self) -> None:
        """Rebuild the in-memory BM25 index from persisted ChromaDB chunks."""
        stored = self._collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        docs = stored.get("documents") or []
        metas = stored.get("metadatas") or []

        self._chunk_lookup.clear()
        self._bm25_ids = []
        tokenized_corpus: list[list[str]] = []

        for cid, text, meta in zip(ids, docs, metas):
            if not text:
                continue
            self._chunk_lookup[cid] = DocumentChunk(
                chunk_id=cid,
                source=str(meta.get("source", "unknown")),
                page_number=int(meta.get("page_number", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
                text=text,
            )
            self._bm25_ids.append(cid)
            tokenized_corpus.append(tokenize(text))

        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Idempotently upsert document chunks into ChromaDB and refresh BM25."""
        if not chunks:
            return 0

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ],
        )
        self._sync_bm25_from_store()
        return len(chunks)

    def _search_dense(self, query: str, top_k: int) -> list[tuple[str, float]]:
        total = len(self._chunk_lookup)
        if total == 0:
            return []
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, total),
            include=["distances"],
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        return [(cid, round(1.0 - float(dist), 4)) for cid, dist in zip(ids, distances)]

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        scored_pairs = [
            (cid, round(float(score), 4))
            for cid, score in zip(self._bm25_ids, scores)
            if score > 0
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)
        return scored_pairs[:top_k]

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANKER_MODEL)
        return self._reranker

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 10,
        mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    ) -> RetrievalResponse:
        """Run retrieval using the requested strategy and track latency."""
        start = time.perf_counter()

        if mode == "dense":
            ranked = self._search_dense(query, top_k=top_k)
        elif mode == "bm25":
            ranked = self._search_bm25(query, top_k=top_k)
        else:
            dense_ids = [cid for cid, _ in self._search_dense(query, top_k=candidate_k)]
            bm25_ids = [cid for cid, _ in self._search_bm25(query, top_k=candidate_k)]
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids])

            if mode == "hybrid" or not fused:
                ranked = [(cid, round(score, 5)) for cid, score in fused[:top_k]]
            else:
                candidates = [cid for cid, _ in fused[:candidate_k]]
                pairs = [(query, self._chunk_lookup[cid].text) for cid in candidates]
                ce_scores = self._get_reranker().predict(pairs)
                ranked = sorted(
                    [(cid, round(float(s), 4)) for cid, s in zip(candidates, ce_scores)],
                    key=lambda item: item[1],
                    reverse=True,
                )[:top_k]

        hits = [
            RetrievalHit(
                chunk_id=cid,
                source=self._chunk_lookup[cid].source,
                page_number=self._chunk_lookup[cid].page_number,
                text=self._chunk_lookup[cid].text,
                score=score,
                retrieval_mode=mode,
            )
            for cid, score in ranked
        ]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return RetrievalResponse(query=query, mode=mode, latency_ms=latency_ms, hits=hits)


if __name__ == "__main__":
    pages = extract_pages("data/meridian_10k_2025.pdf")
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)

    retriever = HybridRetriever()
    indexed = retriever.index_chunks(chunks)
    print(f"Indexed {indexed} chunks into ChromaDB + BM25.\n")

    test_queries = [
        "SOC 2 EU AI Act procurement cycle days",
        "How did the company reduce AI inference expenses?",
    ]
    for q in test_queries:
        print(f"=== QUERY: {q} ===")
        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            res = retriever.search(q, top_k=2, mode=mode)
            top = res.hits[0] if res.hits else None
            summary = f"{top.chunk_id} (score={top.score})" if top else "NO HITS"
            print(f"  [{mode:13s}] {res.latency_ms:6.1f} ms | Top-1: {summary}")
        print()