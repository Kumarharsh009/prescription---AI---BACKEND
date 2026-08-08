import os
import json
import re
import warnings
from pathlib import Path

from dotenv import load_dotenv

# The legacy google.generativeai package prints a deprecation warning on
# import. It still works fine, so we suppress it to keep logs clean.
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

# ============================================================
# 1. ENV
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Optional: model name override (defaults to a current public model).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()


# ============================================================
# 2. Lazy client
# ============================================================

_client = None

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    GENAI_AVAILABLE = False


def _get_client():
    global _client

    if not GENAI_AVAILABLE:
        return None

    if not GEMINI_API_KEY:
        return None

    if _client is None:
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            _client = True  # configured marker
        except Exception as exc:
            print(f"[gemini] configure failed: {exc}")
            return None

    return _client


def _is_placeholder(value):
    """Treat obvious template/placeholder values as 'not configured'."""
    if not value:
        return True

    stripped = value.strip()

    return (
        "<" in stripped
        or ">" in stripped
        or "YOUR_" in stripped
        or "your_" in stripped
        or "CHANGE" in stripped.upper()
    )


def is_available():
    """Return True only if Gemini is configured with a real key."""
    if not GENAI_AVAILABLE:
        return False

    if _is_placeholder(GEMINI_API_KEY):
        return False

    return _get_client() is not None


# ============================================================
# 3. Build a rich context from the analysis result
#
# We preserve ALL original detection information (Roboflow
# confidence, OCR confidence, model name, bounding box, original
# OCR text) so Gemini can make informed normalization decisions
# without us discarding anything.
# ============================================================

def _build_context(analysis):
    """
    Convert the structured analysis into a rich, compact text block
    that Gemini can parse/clean up. Each detection keeps its full
    provenance so the model can weigh confidence and flag uncertainty.
    """
    lines = []

    # Raw structured detections (full provenance preserved)
    for item in analysis.get("prescription", []):
        lines.append(
            "DETECTION "
            f"type={item.get('type', '?')} "
            f"text={json.dumps(item.get('text', ''))} "
            f"roboflow_conf={float(item.get('roboflow_confidence', 0)):.3f} "
            f"ocr_conf={float(item.get('ocr_confidence', 0)):.3f} "
            f"final_score={float(item.get('final_score', 0)):.3f} "
            f"model={item.get('model', '?')} "
            f"bbox={json.dumps(item.get('bbox', {}))} "
            f"valid={item.get('valid')} "
            f"uncertain={item.get('uncertain')} "
            f"container={item.get('container_id')}"
        )

    # Grouped medicines (already grouped by container)
    for key, entries in analysis.get("grouped_medicines", {}).items():
        for entry in entries:
            lines.append(
                f"GROUPED medicine[{key}] text={json.dumps(entry.get('text', ''))} "
                f"uncertain={entry.get('uncertain')} "
                f"final_score={float(entry.get('final_score', 0)):.3f}"
            )

    # Medicine fields / container context
    for field in analysis.get("medicine_fields", []):
        lines.append(
            f"FIELD[{field.get('id')}] text={json.dumps(field.get('text', ''))} "
            f"conf={float(field.get('confidence', 0)):.3f}"
        )

    # Raw OCR candidates (original OCR text from each engine/pass)
    for item in analysis.get("prescription", []):
        for cand in item.get("ocr_candidates", []):
            lines.append(
                f"CANDIDATE text={json.dumps(cand.get('text', ''))} "
                f"conf={float(cand.get('confidence', 0)):.3f} "
                f"engine={cand.get('engine', '')} "
                f"version={cand.get('version', '')}"
            )

    return "\n".join(lines) if lines else "(no detections)"


# ============================================================
# 4. Prompt
#
# Gemini is used ONLY to extract, normalize, organize, and flag
# uncertain text. It must NOT confidently invent medicine names.
# It may normalize to a likely medicine name ONLY when there is
# enough evidence. Warnings are required for uncertain values.
# ============================================================

_SYSTEM_INSTRUCTION = (
    "You are an expert medical prescription parser and pharmacist assistant. "
    "Given the raw OCR / object-detection output extracted from a doctor's "
    "prescription, your job is to EXTRACT, NORMALIZE, ORGANIZE, and FLAG "
    "uncertain text. You are NOT allowed to invent information.\n\n"
    "## Rules\n"
    "1. EXTRACT the real medicine names, doses, durations, frequencies, "
    "instructions, and patient name if present.\n"
    "2. NORMALIZE obvious OCR typos for common medicine names, dosage units, "
    "and frequencies (e.g. 'Tceze' -> 'Dolo 650', 'Paracetemol' -> "
    "'Paracetamol', 'amicillin' -> 'Amoxicillin'). Use your medical knowledge "
    "to infer the intended medicine ONLY when there is strong evidence "
    "(matching known drug names, dosage context, frequency pattern).\n"
    "3. NEVER confidently invent a medicine name. If the recognized text is "
    "too garbled / low confidence and cannot be matched to a known drug, keep "
    "the original text as-is and set 'uncertain': true.\n"
    "4. For every uncertain value, include a warning in the 'warnings' field "
    "such as: \"Medicine name may be incorrectly recognized from "
    "handwriting.\"\n"
    "5. Preserve the original detection information for each medicine: "
    "original OCR text, Roboflow confidence, OCR confidence, model name, and "
    "bounding box. Do not discard any of it.\n"
    "6. Group each medicine with its dosage, duration, frequency, and "
    "instructions.\n"
    "7. If a field is empty or not present, set it to 'Unknown' and flag it "
    "as uncertain only if it is genuinely unrecognizable.\n\n"
    "## Output format\n"
    "Return ONLY valid JSON (no markdown fences) with this exact shape:\n"
    "{\n"
    '  "patient_name": "...",\n'
    '  "medicines": [\n'
    "    {\n"
    '      "name": "...",\n'
    '      "dosage": "...",\n'
    '      "duration": "...",\n'
    '      "frequency": "...",\n'
    '      "instructions": "...",\n'
    '      "uncertain": true|false,\n'
    '      "warnings": ["..."],\n'
    '      "original": {\n'
    '        "ocr_text": "...",\n'
    '        "roboflow_confidence": 0.0,\n'
    '        "ocr_confidence": 0.0,\n'
    '        "model": "...",\n'
    '        "bbox": {}\n'
    "      }\n"
    "    }\n"
    "  ],\n"
    "  \"notes\": \"...\"\n"
    "}\n"
    "If no medicines are recognizable, return an empty medicines array."
)


def enhance_analysis(analysis):
    """
    Use Gemini to produce a clean, structured interpretation of the
    raw analysis. It extracts, normalizes, organizes, and flags
    uncertain text while preserving all original detection info.

    Returns a dict with 'success', 'result' (the parsed JSON), and
    'raw' (the model text). On any failure/missing key, returns
    {'success': False, 'result': None, 'raw': None} so callers can
    gracefully fall back to the raw pipeline output.
    """
    if not is_available():
        return {
            "success": False,
            "result": None,
            "raw": None,
            "reason": "Gemini not configured",
        }

    context = _build_context(analysis)

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            _SYSTEM_INSTRUCTION + "\n\nRaw prescription data:\n" + context
        )
        raw = response.text

        # Strip markdown fences if present
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        parsed = json.loads(cleaned)

        # Ensure the result has the expected top-level keys even if
        # Gemini produced a partial response.
        if not isinstance(parsed, dict):
            raise ValueError("Gemini response is not a JSON object")

        parsed.setdefault("medicines", [])
        parsed.setdefault("patient_name", "Unknown")
        parsed.setdefault("notes", "")
        parsed.setdefault("warnings", [])

        # Coerce each medicine to the expected shape and guarantee the
        # 'original' provenance block exists.
        normalized_medicines = []
        for med in parsed.get("medicines", []):
            if not isinstance(med, dict):
                continue
            med.setdefault("name", "Unknown")
            med.setdefault("dosage", "Unknown")
            med.setdefault("duration", "Unknown")
            med.setdefault("frequency", "Unknown")
            med.setdefault("instructions", "Unknown")
            med.setdefault("uncertain", False)
            med.setdefault("warnings", [])
            med.setdefault("original", {})
            med["original"].setdefault("ocr_text", "")
            med["original"].setdefault("roboflow_confidence", 0.0)
            med["original"].setdefault("ocr_confidence", 0.0)
            med["original"].setdefault("model", "")
            med["original"].setdefault("bbox", {})
            normalized_medicines.append(med)

        parsed["medicines"] = normalized_medicines

        return {
            "success": True,
            "result": parsed,
            "raw": raw,
        }
    except Exception as exc:
        print(f"[gemini] enhancement failed: {exc}")
        return {
            "success": False,
            "result": None,
            "raw": None,
            "reason": str(exc),
        }
