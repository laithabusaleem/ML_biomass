from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import re
import fitz  # PyMuPDF


@dataclass
class Section:
    title: str
    text: str


def extract_text_pymupdf(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    texts: List[str] = []
    for page in doc:
        texts.append(page.get_text("text"))
    return "\n".join(texts)


def _clean_text(t: str) -> str:
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"-\n", "", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def extract_text_robust(pdf_path: Path, enable_ocr: bool = True) -> str:
    """Try multiple extractors with optional OCR fallback for scanned PDFs.

    Order: PyMuPDF -> pdfplumber -> OCR (pytesseract).
    """
    # 1) PyMuPDF
    try:
        doc = fitz.open(str(pdf_path))
        pages = []
        for page in doc:
            text = page.get_text("text") or ""
            pages.append(text)
        text_all = "\n".join(pages)
        if len(text_all.strip()) > 150:
            return _clean_text(text_all)
    except Exception:
        pass

    # 2) pdfplumber
    try:
        import pdfplumber  # type: ignore

        pages = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for p in pdf.pages:
                txt = p.extract_text(layout=True) or ""
                pages.append(txt)
        text_all = "\n".join(pages)
        if len(text_all.strip()) > 150:
            return _clean_text(text_all)
    except Exception:
        pass

    # 3) OCR fallback
    if enable_ocr:
        try:
            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore

            doc = fitz.open(str(pdf_path))
            pages = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                txt = pytesseract.image_to_string(img)
                pages.append(txt)
            return _clean_text("\n".join(pages))
        except Exception:
            pass

    # Best effort: return whatever PyMuPDF produced (even if short)
    try:
        return _clean_text(text_all)  # type: ignore[name-defined]
    except Exception:
        return ""


def segment_text_into_sections(raw_text: str) -> List[Section]:
    # Simple segmentation: split by headings (all-caps lines or lines ending with colon) or empty lines
    lines = [l.strip() for l in raw_text.splitlines()]
    sections: List[Section] = []
    buffer: List[str] = []
    current_title = "Introduction"

    def flush(title: str, buf: List[str]):
        text = "\n".join(buf).strip()
        if text:
            sections.append(Section(title=title, text=text))

    heading_pattern = re.compile(r"^([A-Z][A-Z\s\d\-:,]{3,}|.+:)$")
    for line in lines:
        if heading_pattern.match(line) and len(" ".join(buffer)) > 200:
            flush(current_title, buffer)
            buffer = []
            current_title = line.rstrip(":")
        else:
            buffer.append(line)
    flush(current_title, buffer)
    return sections


def summarize_sections(sections: List[Section], max_chars: int = 1200) -> str:
    # Create a compact summary used to infer persona and arguments
    out: List[str] = []
    total = 0
    for s in sections:
        chunk = f"# {s.title}\n{s.text}\n"
        if total + len(chunk) > max_chars:
            break
        out.append(chunk)
        total += len(chunk)
    return "\n".join(out)


