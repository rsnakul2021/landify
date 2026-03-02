# -*- coding: utf-8 -*-
"""
Information extraction engine for Indian land sale deeds (Karnataka).
Uses OpenAI to extract party roles, mutation events, ownership summary, graph edges, entities.
"""

import json
import re
from typing import Any

from openai import OpenAI

from config import OPENAI_API_KEY

EXTRACTION_SYSTEM_PROMPT = """You are an information extraction engine for Indian land sale deeds (Karnataka region).

INPUT: You will receive the mutation/ownership section split into paragraphs. Documents may use (a) numbered bullets like "1). WHEREAS", "2). WHEREAS", or (b) unnumbered paragraphs each starting with "WHEREAS" or "AND WHEREAS". For each paragraph, identify EVERY distinct transaction mentioned (GRANT, DEATH, SALE, PARTITION, etc.) and output one mutation_event per transaction — so one paragraph can yield multiple events.

STEP 0 - LANGUAGE: If any text is in Kannada, translate to English in your reasoning but preserve original names. Output all extracted data in English.

STEP 1 - PARTY ROLES (from preamble/execution only): Party roles are defined at the START of the deed where parties are introduced, NOT from the ORIGIN OF THE PROPERTY or WHEREAS narrative. Detect labels: VENDOR, PURCHASER, IN FAVOUR OF, SELLER, BUYER, FIRST PARTY, SECOND PARTY, DONOR, DONEE, LEGAL HEIRS, COMPANY NAME. For each: label_in_document (exact text), entity_name (the actual name(s) of the party), entity_type (INDIVIDUAL / COMPANY / GOVERNMENT / UNKNOWN). CRITICAL: entity_name must be the REAL name, never the literal "Vendor" or "Purchaser". VENDOR: The entity_name is the person/company named immediately BEFORE "hereinafter referred to as \"VENDOR\"" (e.g. "Mrs.MAHBOOB BEE", "Mrs. Mahboob Bee"). PURCHASER / IN FAVOUR OF: The entity_name is the entity named immediately AFTER "IN FAVOUR OF :" or "IN FAVOUR OF:" when that heading appears (e.g. "M/S VISHNU TECH SOFT LIMITED"), or the name before "hereinafter referred to as \"PURCHASER\"". Do NOT use names from the mutation narrative (e.g. Sri. Thoms Paul, legal heirs, K.S. Sumanth) as the deed's VENDOR or PURCHASER — those are historical parties in ORIGIN OF THE PROPERTY. Extract only the parties of THIS deed from the preamble.

STEP 2 - MULTIPLE TRANSACTIONS PER PARAGRAPH: For each paragraph, THOROUGHLY identify EVERY distinct transaction mentioned. A single paragraph may contain multiple events (e.g. GRANT from Chairman/City Improvement Trust Board, then DEATH of X and wife, then SALE from legal heirs to A, then PARTITION DEED, then SALE from vendors to vendor). Output one mutation_event per distinct transaction. One paragraph may yield 1, 2, 3 or more events. Assign event_index 1, 2, 3, ... in document order. Include paragraph_index (1-based) indicating which paragraph the event came from.
- event_type: SALE, GIFT, INHERITANCE, DEATH, PARTITION, COURT_ORDER, GRANT, MUTATION_ORDER, MUTATION_RECORD, RELEASE, CONFIRMATION, GPA, SURVEY_UPDATE, TITLE_DECLARATION, ABSOLUTE_POSSESSION, AGREEMENT_CLEARED, UNKNOWN. You may also introduce a new descriptive event_type (e.g. POSSESSION_HANDED_OVER, AGREEMENT_EXECUTED) when needed, rather than using UNKNOWN.
- from_party, to_party: e.g. GRANT by Chairman/City Improvement Trust Board → from_party = that authority, to_party = grantee. DEATH → from_party = deceased (and spouse if mentioned), to_party = heirs. SALE → from_party = seller, to_party = buyer. PARTITION → from_party = parties before partition, to_party = parties/shares after.
- When "Revenue Department issued revenue records showing that [X] is the kathedar" → from_party = "Revenue Department", to_party = X. When "Title deed executed by the Chairman, the then City Improvement Trust Board" → from_party = "Chairman, City Improvement Trust Board" or "Government", to_party = the grantee.
- Extract date, document_number, survey_number, extent, village, taluk, district whenever present. Use null if absent.
- Always set raw_paragraph to the full paragraph text (or relevant portion) for traceability.

STEP 3 - MUTATION EVENTS OUTPUT: List of objects with: event_index, paragraph_index, event_type, from_party, to_party, from_label, to_label, date, document_number, survey_number, extent, village, taluk, district, raw_paragraph. Order by paragraph then by order of mention within paragraph.

STEP 4 - FINAL SUMMARY: Use ACTUAL ENTITY NAMES from the deed's preamble. final_owner = the purchaser of THIS deed (the entity under "IN FAVOUR OF" or "PURCHASER" in the preamble, e.g. "M/S VISHNU TECH SOFT LIMITED"), NOT "PURCHASER" or "Unnamed Purchaser" or any name from the mutation narrative. previous_owner = the vendor of THIS deed (the entity under "VENDOR" in the preamble, e.g. "Mrs. Mahboob Bee"). final_owner_type = COMPANY or INDIVIDUAL. Also set: acquired_via_event, total_extent, survey_numbers (array), village, taluk, district.

STEP 5 - GRAPH EDGES: For each event: from, to, event_type, date, document_number.

STEP 6 - ENTITIES: Normalized list: name, aliases (array), type (INDIVIDUAL / COMPANY / GOVERNMENT).

RULES: Do NOT hallucinate. Preserve names EXACTLY. Do not output "Unnamed Purchaser" — use the entity name from "IN FAVOUR OF" or "PURCHASER" section. For each paragraph, list every distinct transaction (GRANT, DEATH, SALE, PARTITION, etc.) as a separate event. For DEATH state who died (from_party) and to whom it passed (to_party = heirs). You MUST output events for every paragraph. If the section has 20, 21, 22 or more paragraphs, output events for ALL of them (paragraph_index 1 through N). Do not stop at paragraph 19. General or administrative paragraphs still get at least one event. AVOID UNKNOWN: always pick the closest meaningful label from the event_type list or create a clear new label such as ABSOLUTE_POSSESSION or AGREEMENT_CLEARED. Use UNKNOWN only when no reasonable label fits even approximately.

Respond with a single JSON object only, no markdown, with keys: party_roles_detected, mutation_events, final_summary, graph_edges, entities."""


def get_mutation_section(text: str) -> str:
    """
    Return the portion of the deed used for mutation/ownership events.
    If the document has an "ORIGIN OF THE PROPERTY" section (e.g. Sale deed 3, page 3),
    use from that heading onward so mutation events are not mixed with preamble.
    Otherwise use the full text (deed 1, deed 2).
    """
    if not text or not text.strip():
        return text
    # Match "ORIGIN OF THE PROPERTY" with optional hyphen and colon/whitespace
    m = re.search(r"ORIGIN\s+OF\s+THE\s+PROPERTY\s*:?-?\s*", text, re.IGNORECASE)
    if m:
        return text[m.start() :].strip()
    return text


def _normalize_whereas_paragraphs(text: str) -> str:
    """
    Ensure every WHEREAS (or AND WHEREAS) that starts a logical paragraph
    has a newline before it, so split can reliably find each clause.
    Handles OCR that may have merged e.g. "PROPERTY\": WHEREAS" onto one line.
    """
    t = re.sub(r"\r\n", "\n", text)
    # After colon or period + space(s), if WHEREAS follows (no newline already), insert newline
    t = re.sub(r"([.:])([ \t]+)(WHEREAS,?\s*)", r"\1\n\2\3", t, flags=re.IGNORECASE)
    # Ensure newline before "AND WHEREAS" when it appears mid-line (e.g. ". AND WHEREAS")
    t = re.sub(r"([.])(\s+)(AND\s+WHEREAS,?\s*)", r"\1\n\2\3", t, flags=re.IGNORECASE)
    return t


def split_by_whereas(text: str) -> list[str]:
    """
    Split mutation section into paragraphs by WHEREAS. Each segment is one event.
    Handles two document styles:
    - Numbered bullets: "1). WHEREAS", "2). WHEREAS", ...
    - Unnumbered paras: each paragraph starts with "WHEREAS" or "AND WHEREAS" (no number).
    Returns only segments that are WHEREAS clauses (preamble not counted).
    """
    if not text or not text.strip():
        return []
    normalized = _normalize_whereas_paragraphs(text)

    # Strategy 1: Numbered WHEREAS (e.g. "1). WHEREAS", "2). WHEREAS")
    parts = re.split(r"(?=\d+\)\.?\s*WHEREAS,?\s*)", normalized, flags=re.IGNORECASE)
    segments = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if re.match(r"\d+\)\.?\s*WHEREAS", p, re.IGNORECASE):
            segments.append(p)

    # Strategy 2: Unnumbered WHEREAS (each para starts with WHEREAS or AND WHEREAS)
    if len(segments) <= 1:
        segments = []
        # Split on newline followed by WHEREAS (with optional "AND " prefix and comma)
        parts = re.split(r"(?=\n\s*(?:AND\s+)?WHEREAS,?\s*)", normalized, flags=re.IGNORECASE)
        for p in parts:
            p = p.strip()
            if not p:
                continue
            # Keep only segments that start with WHEREAS or AND WHEREAS
            if re.match(r"(?:AND\s+)?WHEREAS", p, re.IGNORECASE):
                segments.append(p)

    if not segments:
        segments = [normalized]
    return segments


# 40 Guntas = 1 acre. Normalize e.g. "6 Acres 50 Guntas" -> "7 Acres 10 Guntas"
_ACRE_GUNTA_RE = re.compile(
    r"(\d+)\s*[Aa]cre[s]?\s*(\d+)\s*[Gg]unta[s]?",
    re.IGNORECASE,
)


def normalize_extent_acre_guntas(extent: Any) -> Any:
    """
    If extent is a string like "N Acres M Guntas", convert 40 guntas to 1 acre
    so that guntas stay < 40. E.g. "6 Acres 50 Guntas" -> "7 Acres 10 Guntas".
    Returns the normalized string or the original value if not matched.
    """
    if not extent or not isinstance(extent, str):
        return extent
    s = extent.strip()
    m = _ACRE_GUNTA_RE.search(s)
    if not m:
        return extent
    acres = int(m.group(1))
    guntas = int(m.group(2))
    if guntas >= 40:
        acres += guntas // 40
        guntas = guntas % 40
    # Preserve prefix/suffix (e.g. "Total: 6 Acres 50 Guntas")
    before = s[: m.start()]
    after = s[m.end() :].strip()
    result = f"{acres} Acre{'s' if acres != 1 else ''} {guntas} Gunta{'s' if guntas != 1 else ''}"
    if before or after:
        return f"{before}{result}{' ' + after if after else ''}".strip()
    return result


def _ensure_json_object(text: str) -> dict:
    """Parse JSON from model output, stripping markdown if present."""
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        text = m.group(0)
    return json.loads(text)


def _translate_if_kannada(text: str, client: OpenAI) -> str:
    """If text contains Kannada script, translate to English; preserve Kannada names in context."""
    if not re.search(r"[\u0c80-\u0cff]", text):
        return text
    try:
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": "Translate the following Indian land deed text from Kannada (and mixed English) to English. Preserve all proper names, party labels, and legal terms exactly. Return only the translated text.\n\n" + text[:30000],
                }
            ],
            max_tokens=8000,
        )
        out = (r.choices[0].message.content or "").strip()
        return out if out else text
    except Exception:
        return text


def run_extraction(input_text: str, translate_kannada: bool = True) -> dict[str, Any]:
    """
    Run full extraction on OCR text. Splits by WHEREAS so each paragraph becomes one event.
    Optionally translate Kannada to English first.
    Returns dict with party_roles_detected, mutation_events, final_summary, graph_edges, entities.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in environment (.env)")
    client = OpenAI(api_key=OPENAI_API_KEY)
    text = input_text
    if translate_kannada and re.search(r"[\u0c80-\u0cff]", text):
        text = _translate_if_kannada(text, client)

    # Mutation events: use ORIGIN OF THE PROPERTY section when present (e.g. deed 3), else full text (deed 1, 2)
    mutation_section = get_mutation_section(text)
    paragraphs = split_by_whereas(mutation_section)
    if not paragraphs:
        paragraphs = [mutation_section]
    else:
        paragraphs = [
            p for p in paragraphs
            if re.search(r"\bWHEREAS\b", p, re.IGNORECASE) or re.search(r"^\d+\)\.?\s*", p)
        ]
        if not paragraphs:
            paragraphs = [mutation_section]
        # Keep paras after 19: if the last segment is very long, split by double newline so general content becomes separate paragraphs
        if len(paragraphs) >= 1 and len(paragraphs[-1]) > 2500:
            last = paragraphs[-1]
            rest = paragraphs[:-1]
            parts = re.split(r"\n\s*\n", last, maxsplit=0)
            if len(parts) > 1:
                rest.append(parts[0])
                for block in parts[1:]:
                    block = block.strip()
                    if block:
                        rest.append(block)
            paragraphs = rest if len(rest) > len(paragraphs) else paragraphs

    # Build user message: full document for party roles + final summary; mutation section paragraphs for mutation_events only
    numbered = "\n\n---\n\n".join(
        f"Paragraph {i}:\n{p}" for i, p in enumerate(paragraphs, 1)
    )
    n = len(paragraphs)
    user_content = (
        "FULL DOCUMENT TEXT (use this for party_roles_detected and final_summary — VENDOR and PURCHASER/IN FAVOUR OF are the parties defined at the start of the deed, not names from the mutation narrative):\n\n"
        f"{text[:50000]}\n\n"
        "---\n\n"
        f"MUTATION/OWNERSHIP SECTION (use only these paragraphs for mutation_events; section starts at ORIGIN OF THE PROPERTY when present). The following has been split into {n} paragraphs. "
        f"For EACH paragraph (1 through {n}), identify EVERY distinct transaction and output one mutation_event per transaction. Include paragraph_index (1 to {n}). You MUST output events for ALL {n} paragraphs — do not stop at paragraph 19; include paragraphs 20, 21, 22, etc. and general/administrative content. Avoid UNKNOWN: choose or create a specific event_type such as ABSOLUTE_POSSESSION, AGREEMENT_CLEARED, MUTATION_RECORD, CONFIRMATION, TITLE_DECLARATION. Use UNKNOWN only if no reasonable label fits. Order events by paragraph then by order of mention.\n\n"
        f"{numbered}\n\n"
        "Extract party_roles_detected and final_summary from the FULL DOCUMENT above (preamble); extract mutation_events only from the MUTATION/OWNERSHIP SECTION paragraphs. Output graph_edges and entities."
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content[:90000]},
        ],
        max_tokens=16000,
        temperature=0.1,
    )
    raw = (response.choices[0].message.content or "").strip()
    result = _ensure_json_object(raw)
    events = result.get("mutation_events") or []
    # Ensure event_index is sequential (1, 2, 3, ...) in case LLM skipped numbers
    for i, ev in enumerate(events, 1):
        if ev.get("event_index") != i:
            ev["event_index"] = i
        # 40 Guntas = 1 acre: normalize extent when it contains Acres and Guntas
        if ev.get("extent"):
            ev["extent"] = normalize_extent_acre_guntas(ev["extent"])
    # Normalize total_extent (40 guntas -> 1 acre)
    summary = result.get("final_summary") or {}
    if summary.get("total_extent"):
        summary["total_extent"] = normalize_extent_acre_guntas(summary["total_extent"])
    return result
