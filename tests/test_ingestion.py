from pathlib import Path
import pymupdf
import pytest
from app.ingestion.pdf_parser import chunk_pages, extract_pages


def _make_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_extract_and_chunk_overlap(tmp_path: Path) -> None:
    pdf_file = _make_pdf(tmp_path / "test.pdf", ["A" * 500 + " " + "B" * 500, "Page two summary."])
    pages = extract_pages(pdf_file)
    assert len(pages) == 2
    assert pages[0].page_number == 1

    chunks = chunk_pages(pages, chunk_size=600, overlap=100)
    assert len(chunks) == 3  # 2 overlapping chunks from page 1 + 1 from page 2
    assert chunks[0].chunk_id == "test.pdf::p1::c0"
    assert chunks[1].chunk_id == "test.pdf::p1::c1"
    assert chunks[2].page_number == 2


def test_invalid_overlap_raises(tmp_path: Path) -> None:
    pdf_file = _make_pdf(tmp_path / "small.pdf", ["Hello world"])
    pages = extract_pages(pdf_file)
    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=200, overlap=200)