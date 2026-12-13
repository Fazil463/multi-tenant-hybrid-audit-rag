import argparse
import re
from pathlib import Path
from typing import Any

import fitz
import pdfplumber
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.db import get_connection, init_db


def table_to_markdown(table: list[list[str | None]]) -> str:
    """Convert extracted PDF table rows into clean Markdown format."""
    cleaned_rows = [
        [re.sub(r"\s+", " ", (cell or "").strip()) for cell in row]
        for row in table
        if any(cell and cell.strip() for cell in row)
    ]
    if len(cleaned_rows) < 2:
        return ""

    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(cleaned_rows[0])) + " |"
    body = ["| " + " | ".join(row) + " |" for row in cleaned_rows[1:]]
    return "\n".join([header, separator, *body])


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split narrative text into overlapping character chunks at sentence/word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            last_period = text.rfind(". ", start, end)
            if last_period > start + (chunk_size // 2):
                end = last_period + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_pdf_records(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract narrative chunks and structured tables with exact page numbers."""
    records: list[dict[str, Any]] = []
    doc_name = pdf_path.name

    with fitz.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        total_pages = len(fitz_doc)
        for page_idx in range(total_pages):
            page_num = page_idx + 1
            chunk_counter = 0

            # Pass 1: Extract structured financial tables using pdfplumber
            plumber_page = plumber_doc.pages[page_idx]
            tables = plumber_page.extract_tables() or []
            for table in tables:
                md_table = table_to_markdown(table)
                if len(md_table) > 40:
                    records.append({
                        "doc_name": doc_name,
                        "page_number": page_num,
                        "chunk_index": chunk_counter,
                        "chunk_type": "table",
                        "content": f"[Document: {doc_name} | Page {page_num} | Financial Table]\n{md_table}",
                    })
                    chunk_counter += 1

            # Pass 2: Extract narrative paragraphs using PyMuPDF (fitz)
            raw_text = fitz_doc[page_idx].get_text("text")
            for piece in chunk_text(raw_text):
                if len(piece) > 50:
                    records.append({
                        "doc_name": doc_name,
                        "page_number": page_num,
                        "chunk_index": chunk_counter,
                        "chunk_type": "narrative",
                        "content": f"[Document: {doc_name} | Page {page_num}]\n{piece}",
                    })
                    chunk_counter += 1

    return records


def ingest_pdf(pdf_path: Path, tenant_id: str = "default") -> int:
    """Parse PDF, compute embeddings in batches, and upsert into PostgreSQL per tenant."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"Parsing {pdf_path.name} for tenant '{tenant_id}'...")
    records = extract_pdf_records(pdf_path)
    if not records:
        print(f"No extractable text found in {pdf_path.name}.")
        return 0

    print(f"Loading embedding model ({settings.embedding_model})...")
    model = SentenceTransformer(settings.embedding_model)
    texts = [r["content"] for r in records]
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )

    with get_connection() as conn:
        with conn.cursor() as cur:
            for record, emb in zip(records, embeddings):
                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        tenant_id, doc_name, page_number, chunk_index, chunk_type, content, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, doc_name, page_number, chunk_index)
                    DO UPDATE SET
                        chunk_type = EXCLUDED.chunk_type,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        tenant_id,
                        record["doc_name"],
                        record["page_number"],
                        record["chunk_index"],
                        record["chunk_type"],
                        record["content"],
                        emb.tolist(),
                    ),
                )

    print(f"Successfully ingested {len(records)} chunks from {pdf_path.name} (tenant='{tenant_id}').")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF into PostgreSQL pgvector.")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to PDF file")
    parser.add_argument("--tenant", type=str, default="default", help="Client or deal room ID")
    args = parser.parse_args()

    init_db()
    ingest_pdf(args.pdf, tenant_id=args.tenant)