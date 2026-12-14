"""Unified PDF parser that routes each page to the best tool: text, table, or scan."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from llm.config import Settings

SCAN_WORD_THRESHOLD = 20


@dataclass
class ParsedPage:
    source: str
    page: int
    page_type: str  # "text" | "table" | "scan"
    tool_used: str
    text: str = ""
    tables: list[str] = field(default_factory=list)


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert a list of table rows into clean GitHub-flavored Markdown."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def extract_text_pymupdf(pdf_path: Path, page_index: int) -> str:
    import fitz  # PyMuPDF

    with fitz.open(pdf_path) as doc:
        return doc[page_index].get_text("text").strip()


def render_page_png(pdf_path: Path, page_index: int, dpi: int = 200) -> bytes:
    import fitz  # PyMuPDF

    with fitz.open(pdf_path) as doc:
        pix = doc[page_index].get_pixmap(dpi=dpi)
        return pix.tobytes("png")


def extract_tables_pdfplumber(
    pdf_path: Path, page_index: int
) -> tuple[str, list[str]]:
    """Extract tables as intact Markdown blocks plus remaining non-table text."""
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        raw_tables = page.extract_tables() or []
        md_tables = [
            md for tbl in raw_tables if (md := table_to_markdown(tbl))
        ]
        # Extract text outside table bounding boxes to avoid duplicating table rows
        found = page.find_tables() or []
        bboxes = [t.bbox for t in found]

        def _not_in_table(obj) -> bool:
            x0 = obj.get("x0", 0)
            top = obj.get("top", 0)
            for bx0, btop, bx1, bbottom in bboxes:
                if bx0 <= x0 <= bx1 and btop <= top <= bbottom:
                    return False
            return True

        filtered = page.filter(_not_in_table) if bboxes else page
        remaining_text = (filtered.extract_text() or "").strip()
        return remaining_text, md_tables


def ocr_page_tesseract(png_bytes: bytes) -> str:
    import pytesseract
    from PIL import Image

    image = Image.open(io.BytesIO(png_bytes))
    return pytesseract.image_to_string(image).strip()


def ocr_page_gemini_vision(
    png_bytes: bytes, settings: Settings
) -> str:
    """Use Gemini Vision API to transcribe a scanned page accurately."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set for Gemini Vision OCR.")

    b64 = base64.b64encode(png_bytes).decode("ascii")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.vision_model}:generateContent?key={settings.gemini_api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Transcribe all readable text and tables from this scanned page accurately. "
                            "Format any tables as Markdown tables. "
                            "Do NOT invent or hallucinate text that is not visible in the image."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }
    with httpx.Client(
        timeout=httpx.Timeout(settings.provider_timeout, connect=10.0)
    ) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        body = response.json()

    candidates = body.get("candidates", [])
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    return "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()


def parse_pdf(pdf_path: Path, settings: Settings) -> list[ParsedPage]:
    """Parse every page of a PDF using the best tool for its page type.

    Routing rules (Lab 2):
    - < 20 words extracted -> scanned page -> Gemini Vision (fallback: Tesseract OCR)
    - Page contains tables -> pdfplumber (tables kept whole + remaining text)
    - Normal text page -> PyMuPDF
    """
    import fitz  # PyMuPDF

    pages: list[ParsedPage] = []
    with fitz.open(pdf_path) as doc:
        num_pages = len(doc)

    for idx in range(num_pages):
        page_num = idx + 1
        raw_text = extract_text_pymupdf(pdf_path, idx)
        word_count = len(raw_text.split())

        # 1. Scanned page detection (< 20 words)
        if word_count < SCAN_WORD_THRESHOLD:
            png_bytes = render_page_png(pdf_path, idx)
            if settings.gemini_api_key:
                try:
                    vision_text = ocr_page_gemini_vision(png_bytes, settings)
                    pages.append(
                        ParsedPage(
                            source=pdf_path.name,
                            page=page_num,
                            page_type="scan",
                            tool_used=f"Gemini Vision ({settings.vision_model})",
                            text=vision_text,
                        )
                    )
                    continue
                except Exception as exc:
                    print(
                        f"[warn] Gemini Vision failed on {pdf_path.name} p.{page_num}: {exc}. "
                        "Falling back to Tesseract OCR."
                    )
            ocr_text = ocr_page_tesseract(png_bytes)
            pages.append(
                ParsedPage(
                    source=pdf_path.name,
                    page=page_num,
                    page_type="scan",
                    tool_used="Tesseract OCR",
                    text=ocr_text,
                )
            )
            continue

        # 2. Table page detection via pdfplumber
        remaining_text, md_tables = extract_tables_pdfplumber(pdf_path, idx)
        if md_tables:
            pages.append(
                ParsedPage(
                    source=pdf_path.name,
                    page=page_num,
                    page_type="table",
                    tool_used="pdfplumber",
                    text=remaining_text,
                    tables=md_tables,
                )
            )
            continue

        # 3. Normal text page via PyMuPDF
        pages.append(
            ParsedPage(
                source=pdf_path.name,
                page=page_num,
                page_type="text",
                tool_used="PyMuPDF",
                text=raw_text,
            )
        )

    return pages
