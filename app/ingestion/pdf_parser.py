import re
from pathlib import Path
import pymupdf
from pydantic import BaseModel


class PageContent(BaseModel):
    source: str
    page_number: int
    text: str
    char_count: int


class DocumentChunk(BaseModel):
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    text: str


def _clean_text(raw: str) -> str:
    """Normalize irregular PDF whitespace while preserving paragraph breaks."""
    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[PageContent]:
    """Extract cleaned text and page metadata from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages: list[PageContent] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            cleaned = _clean_text(page.get_text("text"))
            if cleaned:
                pages.append(
                    PageContent(
                        source=path.name,
                        page_number=idx,
                        text=cleaned,
                        char_count=len(cleaned),
                    )
                )
    return pages


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Split extracted pages into overlapping chunks with deterministic IDs."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    for page in pages:
        start = 0
        chunk_index = 0
        text_len = len(page.text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            segment = page.text[start:end].strip()
            if segment:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{page.source}::p{page.page_number}::c{chunk_index}",
                        source=page.source,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=segment,
                    )
                )
                chunk_index += 1
            if end == text_len:
                break
            start = end - overlap

    return chunks