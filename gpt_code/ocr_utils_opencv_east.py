from typing import List, Optional
import cv2
import numpy as np
import pytesseract
from craft_text_detector import Craft

craft_detector = Craft(output_dir=None, crop_type="poly", cuda=False)

def _detect_east_boxes_on(image, min_confidence=0.2, nms_thresh=0.3):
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
        x0, x1, x2, x3, angles = [geometry[0, i, y] for i in range(5)]

        for x in range(numCols):
            if scoresData[x] < min_confidence:
                continue
            angle = angles[x]
            cos, sin = np.cos(angle), np.sin(angle)
            h = x0[x] + x2[x]
            w = x1[x] + x3[x]
            endX = int(x * 4.0 + cos * x1[x] + sin * x2[x])
            endY = int(y * 4.0 - sin * x1[x] + cos * x2[x])
            startX, startY = endX - w, endY - h
            rects.append((startX, startY, endX, endY))
            confidences.append(float(scoresData[x]))

    boxes = []
    if rects:
        idxs = cv2.dnn.NMSBoxes(
            [(x, y, w - x, h - y) for (x, y, w, h) in rects],
            confidences, min_confidence, nms_thresh
        )
        for i in idxs.flatten():
            x1, y1, x2, y2 = rects[i]
            boxes.append([int(x1 * rW), int(y1 * rH), int(x2 * rW), int(y2 * rH)])
    return boxes


def detect_text_boxes(image, min_confidence=0.2, min_area=150, nms_thresh=0.3):
    boxes = []

    try:
        print("[INFO] EAST detection starting...")
        bgr = image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        boxes = _detect_east_boxes_on(bgr, min_confidence, nms_thresh)
    except Exception as e:
        print(f"[WARN] EAST failed: {e}")
        boxes = []

    if len(boxes) < 2:
        print("[INFO] EAST fallback to CRAFT...")
        try:
            result = craft_detector.detect_text(image)
            polys = result["boxes"]
            for poly in polys:
                x, y, w, h = cv2.boundingRect(np.array(poly, np.int32))
                if w * h >= min_area:
                    boxes.append([x, y, x + w, y + h])
        except Exception as e:
            print(f"[ERROR] CRAFT fallback failed: {e}")
            boxes = []

    if not boxes:
        print("[WARN] No boxes found via EAST or CRAFT.")

    return boxes


def extract_text(image: np.ndarray, boxes: list[list[int]], ocr_configs: Optional[List[str]] = None) -> List[str]:
    if ocr_configs is None:
        ocr_configs = [
            "--psm 11 --oem 3 -l sin",
            "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1",
            "--psm 4 --oem 3 -l sin"
        ]

    texts = []
    h, w = image.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        best = max((pytesseract.image_to_string(crop, config=cfg).strip() for cfg in ocr_configs), key=len, default="")
        texts.append(best)
    return texts


def fallback_ocr_with_config(image, config="--psm 10 --oem 3 -l sin", return_data=False):
    raw = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image, config=config).strip()
    return {"data": raw, "raw_text": text} if return_data else text


def compute_confidence_from_ocr_data(ocr_dict: dict) -> tuple[float, int, int]:
    try:
        confs = [int(c) for c in ocr_dict["data"]["conf"] if c != "-1"]
        avg = round(np.mean(confs), 2) if confs else -1.0
        high = sum(c >= 90 for c in confs)
        words = sum(1 for w in ocr_dict["data"]["text"] if w.strip())
        return avg, high, words
    except Exception:
        return -1.0, 0, 0
