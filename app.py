# -*- coding: utf-8 -*-
"""
PDF OCR pipeline + mutation extraction for Karnataka sale deeds.
- OCR: upload PDFs -> save to data_cleaned.
- Extraction: use saved JSON -> extract parties, events, summary; show in UI.
"""

import json
import tempfile
from pathlib import Path

from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


class ExtractRequest(BaseModel):
    filename: str

from ocr_pipeline import OUTPUT_DIR, run_batch
from extraction import run_extraction

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
DATA_CLEANED = Path(OUTPUT_DIR)
DATA_MUTATION_EXTRACTED = PROJECT_ROOT / "data_mutation_extracted"

app = FastAPI(title="PDF OCR & Deed Extraction", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_MUTATION_EXTRACTED.mkdir(parents=True, exist_ok=True)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    """Serve main UI."""
    index_html = STATIC_DIR / "index.html"
    if not index_html.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_html)


# ---------------------------------------------------------------------------
# API: OCR (parse PDFs)
# ---------------------------------------------------------------------------

@app.post("/api/parse")
async def parse_pdfs(files: list[UploadFile] = File(...)):
    """Upload PDFs, run OCR, save to data_cleaned. Returns status only."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    pdfs = [f for f in files if f.filename and f.filename.lower().endswith(".pdf")]
    if not pdfs:
        raise HTTPException(status_code=400, detail="No PDF files provided")
    saved = []
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        paths = []
        for f in pdfs:
            path = tmp_path / (f.filename or "upload.pdf")
            content = await f.read()
            path.write_bytes(content)
            paths.append(path)
        results = run_batch(paths, OUTPUT_DIR)
    for path, out in results:
        name = path.name
        if isinstance(out, Exception):
            failed.append({"file": name, "error": str(out)})
        else:
            saved.append({"file": name, "output": name.replace(".pdf", ".json")})
    return {"saved": saved, "failed": failed}


# ---------------------------------------------------------------------------
# API: Saved data & extraction
# ---------------------------------------------------------------------------

@app.get("/api/saved-files")
async def list_saved_files():
    """List JSON files in data_cleaned (saved OCR output) for extraction."""
    if not DATA_CLEANED.is_dir():
        return {"files": []}
    files = []
    for p in sorted(DATA_CLEANED.glob("*.json")):
        if p.name.endswith("_extraction.json"):
            continue
        files.append({"id": p.name, "name": p.name})
    return {"files": files}


@app.post("/api/extract")
async def extract_from_saved(body: ExtractRequest):
    """
    Run mutation/ownership extraction on a saved JSON file.
    Body: { "filename": "Sale_deed_1_mutation.json" }.
    Returns full extraction JSON (party_roles_detected, mutation_events, final_summary, graph_edges, entities).
    """
    filename = (body.filename or "").strip()
    if not filename or not filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="filename must be a .json file in data_cleaned")
    path = DATA_CLEANED / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON or read error: {e}")
    text = data.get("cleaned_text") or data.get("raw_text") or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="No cleaned_text or raw_text in file")
    try:
        result = run_extraction(text, translate_kannada=True)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    # Keep events in document (bullet/paragraph) order; do not sort by date
    # Save to data_mutation_extracted (same base filename)
    DATA_MUTATION_EXTRACTED.mkdir(parents=True, exist_ok=True)
    out_path = DATA_MUTATION_EXTRACTED / path.name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return {"extraction": result, "saved_to": out_path.name}


# ---------------------------------------------------------------------------
# API: Saved mutation extracted data (no LLM)
# ---------------------------------------------------------------------------

@app.get("/api/mutation-extracted-files")
async def list_mutation_extracted_files():
    """List JSON files in data_mutation_extracted for viewing without LLM."""
    if not DATA_MUTATION_EXTRACTED.is_dir():
        return {"files": []}
    files = [{"id": p.name, "name": p.name} for p in sorted(DATA_MUTATION_EXTRACTED.glob("*.json"))]
    return {"files": files}


@app.get("/api/mutation-extracted")
async def get_mutation_extracted(filename: str):
    """Return extraction JSON for a file in data_mutation_extracted (no LLM call)."""
    if not filename or not filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="filename must be a .json file")
    path = DATA_MUTATION_EXTRACTED / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"extraction": data}
