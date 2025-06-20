# app/utils/ocr_utils.py
import cv2
import pytesseract
import numpy as np

def detect_text_boxes(image, min_confidence=0.5):
    if len(image.shape) == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    (H, W) = image.shape[:2]
    newW, newH = (320, 320)
    rW, rH = (W / float(newW), H / float(newH))

    resized = cv2.resize(image, (newW, newH))
    blob = cv2.dnn.blobFromImage(resized, 1.0, (newW, newH),
                                 (123.68, 116.78, 103.94), swapRB=True, crop=False)

    net = cv2.dnn.readNet("app/utils/frozen_east_text_detection.pb")
    net.setInput(blob)
    (scores, geometry) = net.forward([
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3"
    ])

    (numRows, numCols) = scores.shape[2:4]
    boxes, confidences = [], []

    for y in range(numRows):
        scoresData = scores[0, 0, y]
        xData0, xData1, xData2, xData3, anglesData = [geometry[0, i, y] for i in range(5)]

        for x in range(numCols):
            if scoresData[x] < min_confidence:
                continue

            angle = anglesData[x]
            cos, sin = np.cos(angle), np.sin(angle)
            h = xData0[x] + xData2[x]
            w = xData1[x] + xData3[x]

            endX = int(x * 4.0 + (cos * xData1[x]) + (sin * xData2[x]))
            endY = int(y * 4.0 - (sin * xData1[x]) + (cos * xData2[x]))
            startX, startY = int(endX - w), int(endY - h)

            boxes.append((startX, startY, endX, endY))
            confidences.append(float(scoresData[x]))

    final_boxes = []
    if boxes:
        indices = cv2.dnn.NMSBoxes(
            [(x1, y1, x2 - x1, y2 - y1) for (x1, y1, x2, y2) in boxes],
            confidences, min_confidence, 0.4
        )
        for i in indices.flatten():
            x1, y1, x2, y2 = boxes[i]
            final_boxes.append([
                int(x1 * rW), int(y1 * rH),
                int(x2 * rW), int(y2 * rH)
            ])
    return final_boxes

def extract_text(image, boxes):
    texts = []
    h, w = image.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        config = "--psm 6 --oem 3 -l sin"
        try:
            text = pytesseract.image_to_string(crop, config=config)
            texts.append(text.strip())
        except Exception:
            texts.append("")
    return texts

def fallback_ocr_with_config(image, config="--psm 6 --oem 3 -l sin", return_data=False):
    raw_data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    raw_text = pytesseract.image_to_string(image, config=config).strip()
    if return_data:
        return {"data": raw_data, "raw_text": raw_text}
    return raw_text

def compute_confidence_from_ocr_data(ocr_data_dict):
    try:
        confs = [int(c) for c in ocr_data_dict['data']['conf'] if c != '-1']
        avg_conf = np.mean(confs) if confs else -1
        high_conf = sum(1 for c in confs if c >= 90)
        total_words = len([w for w in ocr_data_dict['data']['text'] if w.strip()])
        return round(avg_conf, 2), high_conf, total_words
    except Exception:
        return -1, 0, 0
