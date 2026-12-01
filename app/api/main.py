import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.agent.orchestrator import AgentResponse, FinOpsAgent
from app.ingestion.pdf_parser import chunk_pages, extract_pages
from app.mcp_server.finance_db import ensure_database
from app.mcp_server.server import _get_retriever
from app.retrieval.semantic_cache import SemanticCache

UPLOAD_DIR = Path("data/uploads")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class IngestResponse(BaseModel):
    filename: str
    pages_extracted: int
    chunks_indexed: int
    cache_cleared: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_database()
    retriever = _get_retriever()
    cache = SemanticCache()
    app.state.retriever = retriever
    app.state.cache = cache
    app.state.agent = FinOpsAgent(cache=cache)
    yield


app = FastAPI(
    title="FinOps AI Copilot API",
    version="0.4.0",
    description="Hybrid Agentic Financial & Data Copilot with MCP tools, Guardrails, and Semantic Caching.",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


@app.get("/health")
async def health_check(request: Request) -> dict[str, object]:
    retriever = request.app.state.retriever
    cache = request.app.state.cache
    return {
        "status": "ok",
        "indexed_chunks": len(retriever._chunk_lookup),
        "cache_backend": cache.backend,
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(request: Request, file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = UPLOAD_DIR / safe_name
    dest.write_bytes(await file.read())

    pages = extract_pages(dest)
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)
    indexed = request.app.state.retriever.index_chunks(chunks)

    # Invalidate cache because new document knowledge was added
    request.app.state.cache.clear()
    return IngestResponse(
        filename=safe_name,
        pages_extracted=len(pages),
        chunks_indexed=indexed,
        cache_cleared=True,
    )


@app.post("/query", response_model=AgentResponse)
async def query_copilot(request: Request, payload: QueryRequest) -> AgentResponse:
    try:
        return await request.app.state.agent.run(payload.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from None