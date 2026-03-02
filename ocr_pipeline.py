# -*- coding: utf-8 -*-
"""
PDF OCR pipeline: Google Vision OCR -> clean text -> structured JSON.
Web UI: run with .\\run.ps1 (see app.py).
"""

import json
import os
import re
import sys
from pathlib import Path

# PDF to image for Vision API (import as pymupdf to avoid conflict with other 'fitz' packages)
import pymupdf
from google.cloud import vision
from google.oauth2 import service_account


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
API_DIR = PROJECT_ROOT / "api"
OUTPUT_DIR = PROJECT_ROOT / "data_cleaned"

# Headers/footers and noise patterns to strip
HEADER_FOOTER_PATTERNS = [
    r"(?i)Government\s+of\s+Karnataka",
    r"(?i)Government of Karnataka",
    r"\bPage\s*\d+\s+of\s+\d+\b",
    r"^\s*\d+\s*$",  # standalone page number
    r"[-=_#*]{3,}",  # decorative separators
    r"(?i)watermark",
    r"(?i)confidential",
    r"(?i)draft",
]
# Legal markers to preserve (do not break sentence on these)
LEGAL_MARKERS = ("WHEREAS", "WITNESSETH", "WITNESSETH AS FOLLOWS", "NOW THEREFORE", "IN WITNESS WHEREOF")
# Numbered point pattern
NUMBERED_POINT = re.compile(r"^\s*(\d+[\)\.])\s*", re.MULTILINE)


def _find_api_key_path():
    if not API_DIR.is_dir():
        return None
    for f in API_DIR.glob("*.json"):
        return f
    return None


def load_client():
    """Load and return Google Vision client using key file in ./api/."""
    key_path = _find_api_key_path()
    if not key_path or not key_path.is_file():
        raise FileNotFoundError(
            f"No API key JSON found in {API_DIR}. Place your Google service account key there."
        )
    credentials = service_account.Credentials.from_service_account_file(
        str(key_path),
        scopes=["https://www.googleapis.com/auth/cloud-vision"],
    )
    return vision.ImageAnnotatorClient(credentials=credentials)


def _pdf_page_to_image_bytes(pdf_path: Path, page_no: int, dpi: int = 200) -> bytes:
    """Render a single PDF page to PNG bytes."""
    doc = pymupdf.open(pdf_path)
    try:
        page = doc[page_no]
        mat = pymupdf.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def extract_text_from_pdf(client: vision.ImageAnnotatorClient, pdf_path: Path) -> str:
    """
    Send PDF to Google Vision DOCUMENT_TEXT_DETECTION (per page as image).
    Returns full raw text with paragraph structure preserved.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.suffix.lower() == ".pdf":
        raise ValueError(f"Not a PDF file: {pdf_path}")
    doc = pymupdf.open(pdf_path)
    num_pages = len(doc)
    doc.close()

    page_texts = []
    for page_no in range(num_pages):
        image_bytes = _pdf_page_to_image_bytes(pdf_path, page_no)
        image = vision.Image(content=image_bytes)
        response = client.document_text_detection(image=image)
        if response.error.message:
            raise RuntimeError(
                f"Vision API error (page {page_no + 1}): {response.error.message}"
            )
        raw = response.full_text_annotation
        text = raw.text if raw else ""
        page_texts.append(text)
    return "\n\n".join(page_texts)


def clean_text(raw: str) -> str:
    """
    Remove headers/footers, decorative lines, watermarks, captions;
    normalize whitespace and line breaks; merge broken lines; preserve legal structure.
    """
    if not raw or not raw.strip():
        return ""

    text = raw

    # Remove known header/footer and noise lines (line-by-line)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        skip = False
        for pat in HEADER_FOOTER_PATTERNS:
            if re.search(pat, s):
                skip = True
                break
        if skip:
            continue
        # Drop lines that look like image captions (short, often "Fig. 1" etc.)
        if re.match(r"^(Fig\.?|Figure|Image|Photo)\s*\d*\.?\s*$", s, re.I):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Normalize: multiple spaces -> single space
    text = re.sub(r"[ \t]+", " ", text)
    # Multiple newlines -> double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Single newlines that are mid-sentence: merge (heuristic: line doesn't end with .?!)
    lines = text.split("\n")
    merged = []
    buf = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            if buf:
                merged.append(" ".join(buf))
                buf = []
            merged.append("")
            continue
        # Start new paragraph on legal markers or numbered point at line start
        is_legal_start = any(s.upper().startswith(m) for m in LEGAL_MARKERS)
        is_numbered = NUMBERED_POINT.match(s)
        if is_legal_start or (is_numbered and buf):
            if buf:
                merged.append(" ".join(buf))
                buf = []
        buf.append(s)
    if buf:
        merged.append(" ".join(buf))
    text = "\n".join(merged)

    # Remove OCR noise: standalone single non-word symbols
    text = re.sub(r"(?m)^[^\w\s\u0c80-\u0cff]+$", "", text)  # preserve Kannada range
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_into_paragraphs(cleaned_text: str) -> list:
    """Split cleaned text into list of non-empty paragraphs."""
    if not cleaned_text or not cleaned_text.strip():
        return []
    blocks = re.split(r"\n\s*\n", cleaned_text)
    return [p.strip() for p in blocks if p.strip()]


def save_json(
    output_dir: Path,
    file_name: str,
    cleaned_text: str,
    paragraphs: list,
    raw_text: str = None,
) -> Path:
    """
    Save structured JSON to output_dir. file_name should be original PDF name.
    Optionally include raw_text for later use (e.g. translation of Kannada).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = Path(file_name).stem
    out_path = output_dir / f"{base}.json"
    payload = {
        "file_name": file_name,
        "cleaned_text": cleaned_text,
        "paragraphs": paragraphs,
    }
    if raw_text is not None:
        payload["raw_text"] = raw_text
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def process_pdf(pdf_path: Path, client: vision.ImageAnnotatorClient) -> dict:
    """
    Run full pipeline for one PDF: extract -> clean -> paragraphs -> return
    dict suitable for save_json and for later use.
    """
    raw_text = extract_text_from_pdf(client, pdf_path)
    cleaned = clean_text(raw_text)
    paragraphs = split_into_paragraphs(cleaned)
    return {
        "file_name": pdf_path.name,
        "cleaned_text": cleaned,
        "paragraphs": paragraphs,
        "raw_text": raw_text,
    }


def run_batch(pdf_paths: list, output_dir: Path = None) -> list:
    """Process multiple PDFs and save to output_dir. Returns list of (path, result or error)."""
    output_dir = output_dir or OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    client = load_client()
    results = []
    for i, path in enumerate(pdf_paths):
        path = Path(path)
        print(f"[{i + 1}/{len(pdf_paths)}] Processing {path.name}...")
        try:
            data = process_pdf(path, client)
            out_path = save_json(
                output_dir,
                data["file_name"],
                data["cleaned_text"],
                data["paragraphs"],
                raw_text=data.get("raw_text"),
            )
            print(f"  -> Saved {out_path}")
            results.append((path, data))
        except Exception as e:
            print(f"  -> Error: {e}")
            results.append((path, e))
    return results


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        run_batch([Path(p) for p in sys.argv[1:]])
    else:
        print("Usage: python ocr_pipeline.py file1.pdf [file2.pdf ...]")
        print("Or run the web UI: .\\run.ps1")
        sys.exit(0)
