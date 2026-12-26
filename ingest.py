import json
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem

DATA_DIR = Path("data")
CHUNKS_OUT = DATA_DIR / "chunks.json"


def slice_pdf(src: Path, start_page: int = 25, num_pages: int = 15) -> Path:
    # slice a focused window so cpu parsing stays fast
    reader = PdfReader(src)
    writer = PdfWriter()
    end_page = min(start_page + num_pages, len(reader.pages))
    for i in range(start_page, end_page):
        writer.add_page(reader.pages[i])
    dst = src.with_name(f"{src.stem}_slice.pdf")
    with open(dst, "wb") as f:
        writer.write(f)
    return dst


def parse_filing(pdf_path: Path, source_name: str, page_offset: int, start_id: int) -> list[dict]:
    converter = DocumentConverter()
    doc = converter.convert(str(pdf_path)).document

    chunks = []
    text_buf = []
    current_page = None

    def flush_text():
        if not text_buf:
            return
        chunks.append({
            "id": start_id + len(chunks),
            "source": source_name,
            "type": "text",
            "page": current_page,
            "content": "\n".join(text_buf),
        })
        text_buf.clear()

    for item, _ in doc.iterate_items():
        page = (item.prov[0].page_no + page_offset) if item.prov else current_page

        if isinstance(item, TableItem):
            flush_text()
            md_table = item.export_to_markdown(doc=doc).strip()
            if md_table:
                chunks.append({
                    "id": start_id + len(chunks),
                    "source": source_name,
                    "type": "table",
                    "page": page,
                    "content": md_table,
                })
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if not text:
                continue
            if (current_page is not None and page != current_page) or sum(len(t) for t in text_buf) > 1200:
                flush_text()
            current_page = page
            text_buf.append(text)

    flush_text()
    return chunks


SLICES = {
    "aapl_10k.pdf": (20, 30),  # (0-indexed start page, num pages) - adjust to match md&a + item 8
    "nvda_10k.pdf": (35, 30),
}

if __name__ == "__main__":
    pdfs = [p for p in sorted(DATA_DIR.glob("*.pdf")) if not p.stem.endswith("_slice")]
    if not pdfs:
        raise FileNotFoundError("drop at least one .pdf into data/ first")

    all_chunks = []
    for pdf in pdfs:
        start_idx, num_pages = SLICES.get(pdf.name, (25, 20))
        sliced = slice_pdf(pdf, start_page=start_idx, num_pages=num_pages)
        chunks = parse_filing(sliced, source_name=pdf.name, page_offset=start_idx, start_id=len(all_chunks))
        all_chunks.extend(chunks)

    CHUNKS_OUT.write_text(json.dumps(all_chunks, indent=2))
    tables = sum(1 for c in all_chunks if c["type"] == "table")
    print(f"parsed {len(pdfs)} file(s): {len(all_chunks)} chunks ({tables} tables) -> {CHUNKS_OUT}")