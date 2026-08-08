import os
import re
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from inference_sdk import InferenceHTTPClient

# ---- Optional heavy dependencies (OCR) ----
# easyocr, opencv-python and torch are large. We import them lazily
# so this module loads even if they are not installed (the app can
# still boot and report a graceful error on analyze).
try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception:
    easyocr = None
    EASYOCR_AVAILABLE = False

# ============================================================
# 1. PATHS / ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()

# The client is created lazily so the app can start even if the
# key is missing (it will report a friendly error on analyze).
CLIENT = None

if ROBOFLOW_API_KEY:
    CLIENT = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=ROBOFLOW_API_KEY
    )


# ============================================================
# 3. MODELS (tiered)
# ============================================================

PRIMARY_MODEL = "prescription-ccc/25"

MODELS = [
    PRIMARY_MODEL,
    "doctor-prescription-nqh3k/1",
    "prescription-bbaw5/6",
    "my-first-project-3v1hs/12",
]

SUPPORT_MODELS = [
    model for model in MODELS
    if model != PRIMARY_MODEL
]


# ============================================================
# 4. OCR READERS (EasyOCR + optional Tesseract)
# ============================================================

reader = None

# Try to import pytesseract (optional). If missing, we still work
# with EasyOCR alone.
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    pytesseract = None
    TESSERACT_AVAILABLE = False


def _use_gpu():
    """Return True if a CUDA GPU is available for EasyOCR."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def get_ocr_reader():
    """
    Load EasyOCR lazily (once). Use GPU if available, else CPU.
    Returns None if EasyOCR / OpenCV is not installed.
    """
    global reader

    if not (EASYOCR_AVAILABLE and CV2_AVAILABLE):
        print("EasyOCR/OpenCV not available - OCR disabled")
        return None

    if reader is None:
        print("Loading EasyOCR...")
        reader = easyocr.Reader(
            ["en"],
            gpu=_use_gpu(),
            verbose=False,
        )
        print(
            "EasyOCR loaded successfully"
            f" (gpu={_use_gpu()})."
        )

    return reader


# ============================================================
# 5. MEDICINE DICTIONARY (auto-correct common OCR errors)
# ============================================================

MEDICINE_DICTIONARY = {
    "dolo": "Dolo 650",
    "dolo650": "Dolo 650",
    "dolo 650": "Dolo 650",
    "paracetemol": "Paracetamol",
    "paracetamol": "Paracetamol",
    "pcm": "Paracetamol",
    "amoxicilin": "Amoxicillin",
    "amoxicillin": "Amoxicillin",
    "azithromycin": "Azithromycin",
    "azithromycn": "Azithromycin",
    "cetirizine": "Cetirizine",
    "cetrizine": "Cetirizine",
    "omeprazole": "Omeprazole",
    "omeprazol": "Omeprazole",
    "pantoprazole": "Pantoprazole",
    "pantoprazol": "Pantoprazole",
    "metformin": "Metformin",
    "metformn": "Metformin",
    "atorvastatin": "Atorvastatin",
    "amlodipine": "Amlodipine",
    "amlodipne": "Amlodipine",
    "losartan": "Losartan",
    "telmisartan": "Telmisartan",
    "clopidogrel": "Clopidogrel",
    "aspirin": "Aspirin",
    "aspirn": "Aspirin",
    "ibuprofen": "Ibuprofen",
    "ibeprofen": "Ibuprofen",
    "paracetmol": "Paracetamol",
    "domperidone": "Domperidone",
    "pantop D": "Pantoprazole + Domperidone",
    "pantopd": "Pantoprazole + Domperidone",
    "vitamin b12": "Vitamin B12",
    "vit b12": "Vitamin B12",
    "vitb12": "Vitamin B12",
    "calcium": "Calcium",
    "calci": "Calcium",
    "ferrous": "Ferrous Sulphate",
    "iron": "Iron",
    "folic acid": "Folic Acid",
    "folicacid": "Folic Acid",
    "multivitamin": "Multivitamin",
    "multivits": "Multivitamin",
    "levothyroxine": "Levothyroxine",
    "thyroxine": "Thyroxine",
    "insulin": "Insulin",
}


def correct_medicine(text):
    """Auto-correct a raw OCR medicine name using the dictionary."""
    if not text:
        return text, 0.0

    # Normalize for lookup
    norm = re.sub(r"[^a-z0-9 ]", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()

    if norm in MEDICINE_DICTIONARY:
        return MEDICINE_DICTIONARY[norm], 1.0

    # Try partial / fuzzy match: if the normalized text is a prefix
    # that is "close enough" to a known medicine, prefer it.
    best_key = None
    best_score = 0.0
    for key, value in MEDICINE_DICTIONARY.items():
        key_norm = re.sub(r"[^a-z0-9 ]", "", key.lower()).strip()
        if not key_norm:
            continue
        # Simple subsequence similarity
        if norm and (key_norm.startswith(norm) or norm.startswith(key_norm)):
            # Require a reasonably long match to avoid false positives
            shared = len(set(norm) & set(key_norm))
            sim = shared / max(len(set(norm)), len(set(key_norm)), 1)
            if sim >= 0.6 and sim > best_score:
                best_score = sim
                best_key = value

    if best_key:
        return best_key, min(best_score, 0.85)

    return text, 0.0


# ============================================================
# 6. CLASS NORMALIZATION
# ============================================================

def normalize_class(class_name):
    if not class_name:
        return "unknown"

    name = class_name.strip().lower()

    mapping = {
        "medicine name": "medicine_name",
        "medicinename": "medicine_name",
        "medicine_name": "medicine_name",
        "medicine": "medicine_name",
        "dosage unit": "dosage",
        "dosage": "dosage",
        "frequency": "frequency",
        "instruction": "instruction",
        "medicine field": "medicine_field",
        "medicine_field": "medicine_field",
        "doctor seal": "doctor_seal",
    }

    return mapping.get(name, name)


# ============================================================
# 7. BOUNDING BOX
# ============================================================

def get_bbox(prediction):
    x = float(prediction.get("x", 0))
    y = float(prediction.get("y", 0))
    width = float(prediction.get("width", 0))
    height = float(prediction.get("height", 0))

    return {
        "x": x,
        "y": y,
        "width": width,
        "height": height
    }


def bbox_to_corners(bbox):
    x1 = bbox["x"] - bbox["width"] / 2
    y1 = bbox["y"] - bbox["height"] / 2
    x2 = bbox["x"] + bbox["width"] / 2
    y2 = bbox["y"] + bbox["height"] / 2

    return x1, y1, x2, y2


def calculate_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = bbox_to_corners(box1)
    x1_2, y1_2, x2_2, y2_2 = bbox_to_corners(box2)

    intersection_x1 = max(x1_1, x1_2)
    intersection_y1 = max(y1_1, y1_2)
    intersection_x2 = min(x2_1, x2_2)
    intersection_y2 = min(y2_1, y2_2)

    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)

    intersection_area = intersection_width * intersection_height

    area1 = box1["width"] * box1["height"]
    area2 = box2["width"] * box2["height"]

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def center_distance(box1, box2):
    dx = box1["x"] - box2["x"]
    dy = box1["y"] - box2["y"]

    return (dx * dx + dy * dy) ** 0.5


def crop_detection(image, bbox):
    x1, y1, x2, y2 = bbox_to_corners(bbox)

    image_height, image_width = image.shape[:2]

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(image_width, int(x2))
    y2 = min(image_height, int(y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2]


# ============================================================
# 8. CONTAINER (medicine_field) HELPERS
# ============================================================

def is_inside_box(inner_bbox, container_bbox):
    center_x = inner_bbox["x"]
    center_y = inner_bbox["y"]

    x1, y1, x2, y2 = bbox_to_corners(container_bbox)

    pad_x = container_bbox["width"] * 0.05
    pad_y = container_bbox["height"] * 0.05

    return (
        (x1 - pad_x) <= center_x <= (x2 + pad_x)
        and
        (y1 - pad_y) <= center_y <= (y2 + pad_y)
    )


def assign_to_container(detection, container):
    detection["container_id"] = container.get("id")
    detection["container_text"] = container.get("text", "")
    detection["is_within_field"] = True

    return detection


# ============================================================
# 9. OCR PREPROCESSING (optimized multi-pass for bad handwriting)
# ============================================================

def _to_gray(image):
    if image is None:
        return None
    if len(image.shape) == 3:
        try:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except cv2.error:
            return image
    return image


def _deskew(gray):
    """Straighten rotated text using min-area bounding of text contour."""
    try:
        coords = np.column_stack(np.where(gray > 0))
        if coords.size == 0:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.5:
            return gray
        h, w = gray.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(
            gray,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return gray


def _sharpen(gray):
    """Unsharp mask to make handwriting stroke edges crisp."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 3)
    return cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)


def preprocess_crop(crop):
    if crop is None or crop.size == 0:
        return []

    versions = []

    # Resize 2.5x for better small-text recognition
    try:
        enlarged = cv2.resize(
            crop,
            None,
            fx=2.5,
            fy=2.5,
            interpolation=cv2.INTER_CUBIC
        )
    except cv2.error:
        enlarged = crop

    gray = _to_gray(enlarged)
    if gray is None:
        return []

    gray = _deskew(gray)

    # Pass 1: grayscale (fast, reliable)
    versions.append(("gray", gray))

    # Pass 2: CLAHE contrast-enhanced grayscale
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    versions.append(("clahe", clahe.apply(gray)))

    # Pass 3: adaptive threshold (best for uneven lighting/shadows)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )
    versions.append(("adaptive", adaptive))

    # Pass 4: Otsu binarized + sharpened (best for faint handwriting)
    _, otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    versions.append(("otsu_sharp", _sharpen(otsu)))

    return versions


# ============================================================
# 10. TEXT NORMALIZATION
# ============================================================

def normalize_for_compare(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 11. TEXT QUALITY SCORE (improved)
# ============================================================

def text_quality_score(text, field_type):
    text = (text or "").strip()

    if not text:
        return 0.0

    alpha_count = sum(1 for ch in text if ch.isalpha())
    digit_count = sum(1 for ch in text if ch.isdigit())
    total_count = len(text)

    alpha_ratio = alpha_count / total_count if total_count else 0.0
    digit_ratio = digit_count / total_count if total_count else 0.0

    has_vowel = any(ch in "aeiouAEIOU" for ch in text)

    if field_type == "medicine_name":
        if alpha_count == 0:
            return 0.0

        base = alpha_ratio
        length_bonus = min(len(text) / 8.0, 0.15)

        # A "word-like" medicine name should have a vowel
        if not has_vowel and len(text) > 2:
            length_bonus -= 0.05

        return min(base + length_bonus, 1.0)

    if field_type == "dosage":
        has_digit = digit_count > 0
        has_alpha = alpha_count > 0
        if has_digit and has_alpha:
            return min(0.6 + alpha_ratio * 0.4, 1.0)
        if has_digit:
            return 0.5
        if has_alpha:
            return alpha_ratio * 0.5
        return 0.0

    if field_type == "frequency":
        has_digit = digit_count > 0
        has_alpha = alpha_count > 0
        if has_digit and has_alpha:
            return min(0.6 + alpha_ratio * 0.4, 1.0)
        if has_digit:
            return 0.5
        if has_alpha:
            return alpha_ratio * 0.5
        return 0.0

    if field_type == "instruction":
        if alpha_count == 0:
            return 0.0
        return min(alpha_ratio * 0.7 + 0.3, 1.0)

    if alpha_count == 0 and digit_count == 0:
        return 0.0

    return min(alpha_ratio * 0.7 + digit_ratio * 0.3, 1.0)


# ============================================================
# 12. TEXT VALIDATION
# ============================================================

def validate_text(text, field_type):
    text = (text or "").strip()

    if not text:
        return False, "empty"

    if field_type == "medicine_name":
        has_alpha = any(ch.isalpha() for ch in text)
        if not has_alpha:
            return False, "no alphabetic characters (not a word)"
        if len(text) <= 1:
            return False, "too short"
        return True, "ok"

    if field_type in ("dosage", "frequency"):
        has_digit = any(ch.isdigit() for ch in text)
        has_alpha = any(ch.isalpha() for ch in text)
        if not (has_digit or has_alpha):
            return False, "no digits or letters"
        return True, "ok"

    if field_type == "instruction":
        has_alpha = any(ch.isalpha() for ch in text)
        if not has_alpha:
            return False, "no letters"
        return True, "ok"

    return True, "ok"


# ============================================================
# 13. MULTI-ENGINE OCR (EasyOCR + Tesseract)
# ============================================================

def _easyocr_read(ocr_reader, processed):
    try:
        results = ocr_reader.readtext(
            processed,
            detail=1,
            paragraph=False,
        )
    except Exception:
        return []

    texts, confidences = [], []
    for item in results:
        if len(item) != 3:
            continue
        _, text, conf = item
        text = str(text).strip()
        if text:
            texts.append(text)
            confidences.append(float(conf))

    if not texts:
        return []

    return [{
        "text": " ".join(texts),
        "confidence": (sum(confidences) / len(confidences)),
        "engine": "easyocr",
    }]


def _tesseract_read(processed):
    if not TESSERACT_AVAILABLE:
        return []

    try:
        # Convert to a numpy-friendly image for pytesseract
        img = processed
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        data = pytesseract.image_to_data(
            img,
            output_type=pytesseract.Output.DICT,
            config="--psm 6",
        )
    except Exception:
        return []

    words = []
    confs = []
    for i, word in enumerate(data.get("text", [])):
        word = str(word).strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = 0.0
        if conf > 0:
            words.append(word)
            confs.append(conf / 100.0)

    if not words:
        return []

    return [{
        "text": " ".join(words),
        "confidence": (sum(confs) / len(confs)),
        "engine": "tesseract",
    }]


def read_crop(crop, field_type="generic"):
    """
    Run OCR on multiple optimized versions of the crop using both
    EasyOCR and Tesseract (when available). Pick the best candidate
    by combining OCR confidence + text quality + consensus.
    """
    if crop is None or crop.size == 0:
        return "", 0.0, [], 0.0

    ocr_reader = get_ocr_reader()

    versions = preprocess_crop(crop)

    candidates = []

    # If OCR engines are unavailable, return empty gracefully.
    if ocr_reader is None:
        return "", 0.0, [], 0.0

    for version_name, processed in versions:
        # EasyOCR pass
        for cand in _easyocr_read(ocr_reader, processed):
            cand["version"] = version_name
            candidates.append(cand)

        # Tesseract pass
        for cand in _tesseract_read(processed):
            cand["version"] = version_name
            candidates.append(cand)

    if not candidates:
        return "", 0.0, [], 0.0

    # Consensus bonus across engines/versions
    consensus_bonus = 0.0

    for candidate in candidates:
        normalized = normalize_for_compare(candidate["text"])
        if not normalized:
            continue

        agreement_count = 0
        for other in candidates:
            if other is candidate:
                continue
            other_norm = normalize_for_compare(other["text"])
            if other_norm == normalized:
                agreement_count += 1

        if agreement_count >= 2:
            consensus_bonus = max(consensus_bonus, 0.2)
        elif agreement_count == 1:
            consensus_bonus = max(consensus_bonus, 0.1)

    # Apply medicine dictionary correction for medicine names
    for candidate in candidates:
        quality = text_quality_score(candidate["text"], field_type)

        if field_type == "medicine_name":
            corrected, dict_conf = correct_medicine(candidate["text"])
            candidate["dict_confidence"] = dict_conf
            if dict_conf > 0:
                candidate["text"] = corrected
                quality = max(quality, dict_conf)
        else:
            candidate["dict_confidence"] = 0.0

        candidate["quality"] = quality

    for candidate in candidates:
        candidate["score"] = (
            0.55 * candidate["confidence"]
            + 0.35 * candidate["quality"]
            + 0.10 * candidate.get("dict_confidence", 0.0)
            + consensus_bonus
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    best = candidates[0]

    return (
        best["text"],
        best["score"],
        candidates,
        consensus_bonus,
    )


# ============================================================
# 14. DETECTION QUALITY
# ============================================================

def detection_score(detection):
    roboflow_confidence = float(detection.get("roboflow_confidence", 0))
    ocr_confidence = float(detection.get("ocr_confidence", 0))
    model_agreement = float(detection.get("model_agreement", 1))
    text_quality = float(detection.get("text_quality_score", 0))

    return (
        0.30 * roboflow_confidence
        + 0.30 * ocr_confidence
        + 0.20 * model_agreement
        + 0.20 * text_quality
    )


# ============================================================
# 15. MERGE DUPLICATE DETECTIONS
# ============================================================

def merge_detections(detections, iou_threshold=0.35):
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda d: d["roboflow_confidence"],
        reverse=True,
    )

    merged = []
    used = set()

    for i, current in enumerate(detections):
        if i in used:
            continue

        group = [current]
        used.add(i)

        for j in range(i + 1, len(detections)):
            if j in used:
                continue

            other = detections[j]

            if current["type"] != other["type"]:
                continue

            iou = calculate_iou(current["bbox"], other["bbox"])
            distance = center_distance(current["bbox"], other["bbox"])

            current_width = max(current["bbox"]["width"], 1)
            current_height = max(current["bbox"]["height"], 1)

            tolerance = max(current_width, current_height) * 0.25

            if iou >= iou_threshold or distance <= tolerance:
                group.append(other)
                used.add(j)

        model_count = len(set(item["model"] for item in group))

        for item in group:
            item["model_agreement"] = model_count / len(MODELS)
            item["detection_score"] = detection_score(item)

        group.sort(key=lambda x: x["detection_score"], reverse=True)

        best = group[0]
        best["model_agreement"] = model_count / len(MODELS)
        best["merged_models"] = list(set(item["model"] for item in group))
        best["merged_count"] = len(group)

        merged.append(best)

    return merged


# ============================================================
# 16. PARALLEL MODEL INFERENCE
# ============================================================

def _infer_one_model(model_id, image_path):
    """Run a single Roboflow inference. Returns (model_id, result_dict)."""
    try:
        result = CLIENT.infer(str(image_path), model_id=model_id)
        return model_id, {
            "success": True,
            "infer": result,
            "error": None,
        }
    except Exception as exc:
        return model_id, {
            "success": False,
            "infer": None,
            "error": str(exc),
        }


def run_all_models(image_path):
    """
    Run all Roboflow models in parallel using a thread pool.
    This is MUCH faster than running them one after another.
    """
    results = {}

    with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
        futures = {
            executor.submit(_infer_one_model, mid, image_path): mid
            for mid in MODELS
        }

        for future in as_completed(futures):
            model_id, payload = future.result()
            results[model_id] = payload

    return results


# ============================================================
# 17. ANALYZE PRESCRIPTION
# ============================================================

def analyze_prescription(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not CV2_AVAILABLE:
        raise RuntimeError(
            "OpenCV not installed - cannot process image. "
            "Add opencv-python to requirements."
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # --------------------------------------------------------
    # Run all models in parallel
    # --------------------------------------------------------

    print("\nRunning models in parallel...")

    model_results = run_all_models(image_path)

    all_detections = []
    model_summary = {}

    for model_id in MODELS:
        payload = model_results.get(model_id, {"success": False})

        if not payload["success"]:
            print(f"Model failed: {model_id}: {payload['error']}")
            model_summary[model_id] = {
                "success": False,
                "error": payload["error"],
            }
            continue

        predictions = payload["infer"].get("predictions", [])

        model_summary[model_id] = {
            "success": True,
            "detections": len(predictions),
            "tier": "primary" if model_id == PRIMARY_MODEL else "support",
        }

        for prediction in predictions:
            original_class = prediction.get("class", "")
            normalized_type = normalize_class(original_class)

            if normalized_type == "doctor_seal":
                continue

            confidence = float(prediction.get("confidence", 0))
            bbox = get_bbox(prediction)

            model_tier = "primary" if model_id == PRIMARY_MODEL else "support"

            detection = {
                "model": model_id,
                "model_tier": model_tier,
                "type": normalized_type,
                "original_class": original_class,
                "roboflow_confidence": confidence,
                "bbox": bbox,
            }

            if model_tier == "primary":
                detection["roboflow_confidence_weighted"] = min(
                    confidence * 1.10, 1.0
                )
            else:
                detection["roboflow_confidence_weighted"] = confidence

            all_detections.append(detection)

    raw_detection_count = len(all_detections)
    print(f"\nRaw usable detections: {raw_detection_count}")

    # --------------------------------------------------------
    # Split containers from content detections
    # --------------------------------------------------------

    containers = []
    content_detections = []

    for detection in all_detections:
        if detection["type"] == "medicine_field":
            containers.append(detection)
        else:
            content_detections.append(detection)

    # --------------------------------------------------------
    # Remove very low confidence detections
    # --------------------------------------------------------

    filtered = [
        d for d in content_detections
        if d["roboflow_confidence"] >= 0.40
    ]

    # --------------------------------------------------------
    # Merge duplicate boxes
    # --------------------------------------------------------

    merged = merge_detections(filtered, iou_threshold=0.35)
    print(f"Merged detections: {len(merged)}")

    # --------------------------------------------------------
    # OCR each merged detection
    # --------------------------------------------------------

    prescription = []

    for detection in merged:
        crop = crop_detection(image, detection["bbox"])

        text, ocr_score, candidates, consensus = read_crop(
            crop, detection["type"]
        )

        detection["text"] = text
        detection["ocr_confidence"] = ocr_score
        detection["ocr_candidates"] = [
            {
                "text": c["text"],
                "confidence": round(c["confidence"], 4),
                "quality": round(c.get("quality", 0), 4),
                "version": c["version"],
                "engine": c.get("engine", ""),
            }
            for c in candidates
        ]
        detection["ocr_consensus_bonus"] = consensus

        quality = text_quality_score(text, detection["type"])
        detection["text_quality_score"] = quality

        is_valid, reason = validate_text(text, detection["type"])
        detection["valid"] = is_valid
        detection["invalid_reason"] = None if is_valid else reason
        detection["uncertain"] = (not is_valid or quality < 0.35)

        detection["final_score"] = detection_score(detection)

        prescription.append(detection)

    # --------------------------------------------------------
    # OCR each medicine_field container (context only)
    # --------------------------------------------------------

    container_data = []

    for index, container in enumerate(containers, start=1):
        container["id"] = index
        crop = crop_detection(image, container["bbox"])
        text, ocr_score, _, _ = read_crop(crop, "instruction")
        container["text"] = text
        container["ocr_confidence"] = ocr_score
        container_data.append(container)

    # --------------------------------------------------------
    # Assign each detection to its container field
    # --------------------------------------------------------

    for detection in prescription:
        best_container = None
        best_area_ratio = 0.0

        detection["is_within_field"] = False
        detection["container_id"] = None
        detection["container_text"] = ""

        for container in container_data:
            if not is_inside_box(detection["bbox"], container["bbox"]):
                continue

            area_ratio = (
                (detection["bbox"]["width"] * detection["bbox"]["height"])
                / max(
                    (container["bbox"]["width"] * container["bbox"]["height"]),
                    1,
                )
            )

            if area_ratio > best_area_ratio:
                best_area_ratio = area_ratio
                best_container = container

        if best_container is not None:
            assign_to_container(detection, best_container)

    # --------------------------------------------------------
    # Group medicine entries by container
    # --------------------------------------------------------

    grouped_medicines = {}

    for detection in prescription:
        if detection["type"] != "medicine_name":
            continue

        key = detection.get("container_id") or "unassigned"
        grouped_medicines.setdefault(key, []).append(detection)

    # --------------------------------------------------------
    # Sort by vertical position
    # --------------------------------------------------------

    prescription.sort(key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))

    for index, item in enumerate(prescription, start=1):
        item["id"] = index

    # --------------------------------------------------------
    # Needs verification
    # --------------------------------------------------------

    needs_verification = []

    for item in prescription:
        if item.get("uncertain"):
            needs_verification.append({
                "id": item["id"],
                "type": item["type"],
                "text": item["text"],
                "reason": item["invalid_reason"] or "low text quality",
                "final_score": round(item["final_score"], 4),
            })

    # --------------------------------------------------------
    # Final response
    # --------------------------------------------------------

    return {
        "success": True,
        "filename": image_path.name,
        "models": MODELS,
        "primary_model": PRIMARY_MODEL,
        "model_summary": model_summary,
        "raw_detection_count": raw_detection_count,
        "container_count": len(container_data),
        "processed_detection_count": len(prescription),
        "medicine_fields": [
            {
                "id": c["id"],
                "text": c.get("text", ""),
                "bbox": c["bbox"],
                "confidence": round(c.get("roboflow_confidence", 0), 4),
            }
            for c in container_data
        ],
        "grouped_medicines": {
            str(key): [
                {
                    "id": m["id"],
                    "text": m.get("text", ""),
                    "uncertain": m.get("uncertain", True),
                    "final_score": round(m.get("final_score", 0), 4),
                }
                for m in entries
            ]
            for key, entries in grouped_medicines.items()
        },
        "prescription": prescription,
        "needs_verification": needs_verification,
        "original_filename": image_path.name,
    }
