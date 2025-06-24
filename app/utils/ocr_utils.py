import cv2
import numpy as np
import pytesseract
from craft_text_detector import Craft
from app.utils.image_utils import fallback_fixed_grid  # Grid fallback utility

craft_detector = Craft(output_dir=None, crop_type="poly", cuda=False)

def _detect_east_boxes_on(image, min_confidence=0.1, nms_thresh=0.1):
    net = cv2.dnn.readNet("app/utils/frozen_east_text_detection.pb")
    H, W = image.shape[:2]
    newW, newH = (320, 320)
    rW, rH = W / float(newW), H / float(newH)

    blob = cv2.dnn.blobFromImage(image, 1.0, (newW, newH),
                                 (123.68, 116.78, 103.94), swapRB=True, crop=False)
    net.setInput(blob)
    scores, geometry = net.forward([
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3"
    ])

    (numRows, numCols) = scores.shape[2:4]
    rects, confidences = [], []

    for y in range(numRows):
        scoresData = scores[0, 0, y]
        x0 = geometry[0, 0, y]
        x1 = geometry[0, 1, y]
        x2 = geometry[0, 2, y]
        x3 = geometry[0, 3, y]
        angles = geometry[0, 4, y]

        for x in range(numCols):
            if scoresData[x] < min_confidence:
                continue

            angle = angles[x]
            cos, sin = np.cos(angle), np.sin(angle)
            h = x0[x] + x2[x]
            w = x1[x] + x3[x]
            endX = int(x * 4.0 + cos * x1[x] + sin * x2[x])
            endY = int(y * 4.0 - sin * x1[x] + cos * x2[x])
            startX = endX - w
            startY = endY - h
            rects.append((startX, startY, endX, endY))
            confidences.append(float(scoresData[x]))

    boxes = []
    if rects:
        idxs = cv2.dnn.NMSBoxes(
            [(x, y, w - x, h - y) for (x, y, w, h) in rects],
            confidences, min_confidence, nms_thresh
        )
        if len(idxs) > 0:
            for i in idxs.flatten():
                x1, y1, x2, y2 = rects[i]
                boxes.append([
                    int(x1 * rW), int(y1 * rH),
                    int(x2 * rW), int(y2 * rH)
                ])
    return boxes

def detect_text_boxes(image, min_confidence=0.1, min_area=300, nms_thresh=0.1):
    boxes = []

    # --- 1. Try CRAFT ---
    try:
        print("[INFO] Trying CRAFT detector...")
        result = craft_detector.detect_text(image)
        polys = result["boxes"]
        for poly in polys:
            x, y, w, h = cv2.boundingRect(np.array(poly, np.int32))
            if w * h >= min_area:
                boxes.append([x, y, x + w, y + h])
    except Exception as e:
        print(f"[WARN] CRAFT failed: {e}")
        boxes = []

    # --- 2. Fallback to EAST ---
    if not boxes:
        print("[INFO] Falling back to EAST...")
        bgr = image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        boxes = _detect_east_boxes_on(bgr, min_confidence, nms_thresh)

    # --- 3. Fallback to grid slicing if both fail ---
    if not boxes:
        print("[WARN] No text boxes detected by either CRAFT or EAST.")
        print("[INFO] Falling back to grid-based slicing (4x4)...")
        boxes = fallback_fixed_grid(image, grid_size=(4, 4))

    return boxes

def extract_text(image, boxes, ocr_configs=None):
    """
    Extract text from cropped regions using pytesseract with multiple configs.
    Returns a list of best-matching text strings (one per box).
    """
    if ocr_configs is None:
        ocr_configs = [
            "--psm 4 --oem 3 -l sin",
            "--psm 6 --oem 3 -l sin",
            "--psm 11 --oem 3 -l sin"
        ]

    texts = []
    h, w = image.shape[:2]

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)

        if x2 <= x1 or y2 <= y1:
            print(f"[WARN] Skipping invalid box #{i}: {x1, y1, x2, y2}")
            continue

        crop = image[y1:y2, x1:x2]
        best_text = ""
        max_len = 0

        for cfg in ocr_configs:
            try:
                result = pytesseract.image_to_string(crop, config=cfg).strip()
                if len(result) > max_len:
                    best_text = result
                    max_len = len(result)
            except Exception as e:
                print(f"[ERROR] OCR failed on box #{i} with config '{cfg}': {e}")

        texts.append(best_text)

    return texts

def fallback_ocr_with_config(image, config="--psm 10 --oem 3 -l sin", return_data=False):
    raw = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image, config=config).strip()
    if return_data:
        return {"data": raw, "raw_text": text}
    return text

def compute_confidence_from_ocr_data(ocr_dict):
    try:
        confs = [int(c) for c in ocr_dict["data"]["conf"] if c != "-1"]
        avg = float(np.mean(confs)) if confs else -1
        high = sum(1 for c in confs if c >= 90)
        words = len([w for w in ocr_dict["data"]["text"] if w.strip()])
        return round(avg, 2), high, words
    except Exception:
        return -1, 0, 0
