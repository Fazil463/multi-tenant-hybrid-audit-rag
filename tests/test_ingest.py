from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingest import chunk_text, extract_pdf_records, table_to_markdown


def test_table_to_markdown_valid_financial_table() -> None:
    raw_table = [
        ["Metric (INR Cr)", "FY2025", "FY2026"],
        ["Revenue from\nOperations", "1,63,047", "1,78,510"],
        ["Net Profit", "26,713", "29,405"],
    ]
    result = table_to_markdown(raw_table)
    lines = result.splitlines()
    assert len(lines) == 4
    assert lines[0] == "| Metric (INR Cr) | FY2025 | FY2026 |"
    assert lines[2] == "| Revenue from Operations | 1,63,047 | 1,78,510 |"


def test_chunk_text_respects_sentence_boundaries_and_overlap() -> None:
    sentence = "Consolidated operating margin expanded by 140 basis points year-over-year. "
    chunks = chunk_text(sentence * 10, chunk_size=250, overlap=80)
    assert len(chunks) > 2
    for chunk in chunks[:-1]:
        assert len(chunk) <= 250
        assert chunk.endswith(".")


@patch("src.ingest.pdfplumber.open")
@patch("src.ingest.fitz.open")
def test_extract_pdf_records_preserves_page_numbers_and_types(
    mock_fitz_open: MagicMock,
    mock_plumber_open: MagicMock,
) -> None:
    fitz_page_1 = MagicMock()
    fitz_page_1.get_text.return_value = (
        "Page one executive summary discussing consolidated revenue growth and capital allocation."
    )
    mock_fitz_doc = MagicMock()
    mock_fitz_doc.__len__.return_value = 1
    mock_fitz_doc.__getitem__.side_effect = lambda idx: [fitz_page_1][idx]
    mock_fitz_open.return_value.__enter__.return_value = mock_fitz_doc

    plumber_page_1 = MagicMock()
    plumber_page_1.extract_tables.return_value = [
        [
            ["Segment", "FY25 Revenue", "FY26 Revenue"],
            ["Financial Services", "42,100", "48,900"],
        ]
    ]
    mock_plumber_doc = MagicMock()
    mock_plumber_doc.pages = [plumber_page_1]
    mock_plumber_open.return_value.__enter__.return_value = mock_plumber_doc

    records = extract_pdf_records(Path("data/raw/annual_report_2026.pdf"))
    assert len(records) == 2
    assert records[0]["page_number"] == 1
    assert records[0]["chunk_type"] == "table"
    assert records[1]["chunk_type"] == "narrative"