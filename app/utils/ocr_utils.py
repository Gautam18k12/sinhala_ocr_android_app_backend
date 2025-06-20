# app/utils/ocr_utils.py

import cv2
import numpy as np
import pytesseract

# --- Utility: compute IoU for two boxes ---
def _iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(areaA + areaB - inter + 1e-6)

# === Method A: OpenCV EAST (Primary) + filtering ===
def detect_text_boxes(image, min_confidence=0.7, min_area=500):
    """
    1) Run EAST at 320×320.
    2) Raise threshold to 0.7.
    3) Discard boxes with area < min_area or extreme aspect ratios.
    """
    # ensure 3‑channel
    if image.ndim == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    H, W = image.shape[:2]
    newW, newH = (320, 320)
    rW, rH = (W / newW, H / newH)

    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (newW, newH)),
        scalefactor=1.0,
        size=(newW, newH),
        mean=(123.68, 116.78, 103.94),
        swapRB=True, crop=False
    )
    net = cv2.dnn.readNet("app/utils/frozen_east_text_detection.pb")
    net.setInput(blob)
    scores, geometry = net.forward([
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3"
    ])

    boxes, confidences = [], []
    numRows, numCols = scores.shape[2:4]
    for y in range(numRows):
        for x in range(numCols):
            score = scores[0, 0, y, x]
            if score < min_confidence:
                continue
            # geometry
            offsetX, offsetY = x * 4.0, y * 4.0
            angle = geometry[0, 4, y, x]
            cosA, sinA = np.cos(angle), np.sin(angle)
            h = geometry[0, 0, y, x] + geometry[0, 2, y, x]
            w = geometry[0, 1, y, x] + geometry[0, 3, y, x]
            endX = int(offsetX + cosA * geometry[0, 1, y, x] + sinA * geometry[0, 2, y, x])
            endY = int(offsetY - sinA * geometry[0, 1, y, x] + cosA * geometry[0, 2, y, x])
            startX = int(endX - w)
            startY = int(endY - h)
            boxes.append((startX, startY, endX, endY))
            confidences.append(float(score))

    # NMS
    indices = cv2.dnn.NMSBoxes(
        [ (x, y, x2-x, y2-y) for x,y,x2,y2 in boxes ],
        confidences, min_confidence, 0.4
    )
    east_boxes = []
    if len(indices):
        for i in indices.flatten():
            x1,y1,x2,y2 = boxes[i]
            # rescale
            rx1, ry1 = int(x1 * rW), int(y1 * rH)
            rx2, ry2 = int(x2 * rW), int(y2 * rH)
            # filter small or crazy aspect
            area = (rx2-rx1)*(ry2-ry1)
            ar = (ry2-ry1)/(float(rx2-rx1)+1e-6)
            if area < min_area or ar > 10 or ar < 0.1:
                continue
            east_boxes.append([rx1, ry1, rx2, ry2])

    return east_boxes


# === Method B: contour-based fallback, limited to gaps ===
def _contour_boxes(image, min_area=500):
    """
    Simple binarize+contours; area threshold only.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    # quick OTSU + invert
    _, th = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # close small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    close = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w*h < min_area:
            continue
        boxes.append([x,y,x+w,y+h])
    return boxes


def detect_and_fuse_boxes(image):
    """
    1) EAST → E
    2) Contours → C only where EAST missed large regions
    3) Fuse boxes by IoU >0.3 → drop duplicates
    """
    E = detect_text_boxes(image)
    C = _contour_boxes(image)

    # pick only those contours that do not overlap any EAST box heavily
    new_C = []
    for cb in C:
        if all(_iou(cb, eb) < 0.3 for eb in E):
            new_C.append(cb)

    # final = EAST + these contours
    final = E + new_C
    return final


# === OCR per region ===
def extract_text(image, boxes):
    texts = []
    H, W = image.shape[:2]
    for x1,y1,x2,y2 in boxes:
        # clamp
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2<=x1 or y2<=y1: continue
        crop = image[y1:y2, x1:x2]
        # try two PSM modes: sparse (11) then block (6)
        for psm in (11, 6):
            config = f"--oem 3 --psm {psm} -l sin"
            text = pytesseract.image_to_string(crop, config=config).strip()
            if text:
                texts.append(text)
                break
        else:
            texts.append("")  # no text found
    return texts


# === Fallback full-image OCR ===
def fallback_ocr(image):
    config = "--oem 3 --psm 6 -l sin"
    return pytesseract.image_to_string(image, config=config).strip()
