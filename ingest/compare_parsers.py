"""Compare multiple parsing tools on a text page, table page, and scanned page.

Usage:
    python -m ingest.compare_parsers docs/your_file.pdf --text-page 1 --table-page 2 --scan-page 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llm.config import load_settings

from .parser import (
    extract_tables_pdfplumber,
    extract_text_pymupdf,
    ocr_page_gemini_vision,
    ocr_page_tesseract,
    render_page_png,
)


def _preview(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    if not flat:
        return "(empty)"
    return flat[:limit] + ("..." if len(flat) > limit else "")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare PDF parsers across text, table, and scanned pages."
    )
    parser.add_argument("pdf", type=Path, help="Path to a PDF file")
    parser.add_argument("--text-page", type=int, default=1, help="1-based page number of a normal text page")
    parser.add_argument("--table-page", type=int, default=None, help="1-based page number of a table page")
    parser.add_argument("--scan-page", type=int, default=None, help="1-based page number of a scanned page")
    args = parser.parse_args()

    settings = load_settings()
    rows: list[tuple[str, str, str, str]] = []

    # 1. Text page comparison
    idx = args.text_page - 1
    pymupdf_txt = extract_text_pymupdf(args.pdf, idx)
    plumber_txt, _ = extract_tables_pdfplumber(args.pdf, idx)
    rows.append(("Text", "PyMuPDF", _preview(pymupdf_txt), "Review output manually"))
    rows.append(("Text", "pdfplumber", _preview(plumber_txt), "Review output manually"))

    # 2. Table page comparison
    if args.table_page is not None:
        t_idx = args.table_page - 1
        t_pymupdf = extract_text_pymupdf(args.pdf, t_idx)
        _, t_tables = extract_tables_pdfplumber(args.pdf, t_idx)
        rows.append(("Table", "PyMuPDF", _preview(t_pymupdf), "Loses column alignment / splits rows"))
        rows.append((
            "Table",
            "pdfplumber",
            _preview("\n".join(t_tables)),
            f"Extracted {len(t_tables)} intact Markdown table(s)",
        ))

    # 3. Scanned page comparison
    if args.scan_page is not None:
        s_idx = args.scan_page - 1
        png = render_page_png(args.pdf, s_idx)
        try:
            tess = ocr_page_tesseract(png)
        except Exception as exc:
            tess = f"(error: {exc})"
        rows.append(("Scan", "Tesseract OCR", _preview(tess), "Check for OCR typos / layout errors"))

        if settings.gemini_api_key:
            try:
                gem = ocr_page_gemini_vision(png, settings)
            except Exception as exc:
                gem = f"(error: {exc})"
            rows.append((
                "Scan",
                f"Gemini Vision ({settings.vision_model})",
                _preview(gem),
                "Verify manually against original scan",
            ))

    print("| Page type | Tool | What came out | What was wrong |")
    print("|-----------|------|---------------|----------------|")
    for page_type, tool, output, issues in rows:
        safe_out = output.replace("|", "\\|")
        safe_err = issues.replace("|", "\\|")
        print(f"| {page_type} | {tool} | {safe_out} | {safe_err} |")


if __name__ == "__main__":
    main()
