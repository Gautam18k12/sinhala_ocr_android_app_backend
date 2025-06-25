import cv2
import numpy as np
import pytesseract
from craft_text_detector import Craft

craft_detector = Craft(output_dir=None, crop_type="poly", cuda=False)

def detect_text_boxes(image, min_confidence=0.1, min_area=300, nms_thresh=0.1):
    boxes = []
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

    if not boxes:
        print("[INFO] Falling back to EAST...")
        bgr = image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        boxes = _detect_east_boxes_on(bgr, min_confidence, nms_thresh)

    if not boxes:
        print("[WARN] No text boxes detected by either CRAFT or EAST.")
    else:
        boxes.sort(key=lambda b: (b[1] // 50, b[0]))

    return boxes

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

    rects, confidences = [], []
    numRows, numCols = scores.shape[2:4]
    for y in range(numRows):
        for x in range(numCols):
            if scores[0, 0, y, x] < min_confidence:
                continue
            angle = geometry[0, 4, y, x]
            cos, sin = np.cos(angle), np.sin(angle)
            h = geometry[0, 0, y, x] + geometry[0, 2, y, x]
            w = geometry[0, 1, y, x] + geometry[0, 3, y, x]
            endX = int(x * 4.0 + cos * geometry[0, 1, y, x] + sin * geometry[0, 2, y, x])
            endY = int(y * 4.0 - sin * geometry[0, 1, y, x] + cos * geometry[0, 2, y, x])
            startX, startY = endX - w, endY - h
            rects.append((int(startX), int(startY), int(endX), int(endY)))
            confidences.append(float(scores[0, 0, y, x]))

    boxes = []
    idxs = cv2.dnn.NMSBoxes(
        [(x, y, ex - x, ey - y) for (x, y, ex, ey) in rects],
        confidences, min_confidence, nms_thresh
    )
    if len(idxs) > 0:
        for i in idxs.flatten():
            x1, y1, x2, y2 = rects[i]
            boxes.append([int(x1 * rW), int(y1 * rH), int(x2 * rW), int(y2 * rH)])
    return boxes

def extract_text(image, boxes):
    texts = []
    config = "--psm 4 --oem 3 -l sin"
    h, w = image.shape[:2]

    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        text = pytesseract.image_to_string(crop, config=config).strip()
        texts.append(text)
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
