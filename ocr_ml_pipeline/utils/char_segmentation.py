import os
import cv2
import numpy as np
import pytesseract

def segment_characters(binary_image: np.ndarray, output_dir="debug_output/chars", return_boxes=False) -> tuple:
    """
    Segment characters from a binarized image and return valid cropped characters and their boxes.
    Filters out noise based on area, aspect ratio, and OCR confidence.
    """
    os.makedirs(output_dir, exist_ok=True)
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 150
    max_area = 3000
    min_confidence = 40

    char_regions = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h)

        if area < min_area or area > max_area:
            continue
        if aspect_ratio < 0.2 or aspect_ratio > 3.5:
            continue

        # Extract and optionally filter by OCR confidence
        char_img = binary_image[y:y + h, x:x + w]
        try:
            raw = pytesseract.image_to_data(char_img, config="--psm 10 --oem 3 -l sin", output_type=pytesseract.Output.DICT)
            confs = [int(c) for c in raw["conf"] if c != "-1"]
            avg_conf = np.mean(confs) if confs else 0
            if avg_conf < min_confidence:
                continue
        except:
            continue

        char_regions.append((x, y, w, h))

    # Sort top-to-bottom, then left-to-right
    char_regions = sorted(char_regions, key=lambda r: (r[1] // 20, r[0]))

    extracted = []
    boxes = []
    for i, (x, y, w, h) in enumerate(char_regions):
        char_img = binary_image[y:y + h, x:x + w]
        save_path = os.path.join(output_dir, f"char_{i + 1:02}.png")
        cv2.imwrite(save_path, char_img)
        extracted.append(char_img)
        boxes.append([x, y, x + w, y + h])

    if return_boxes:
        return extracted, boxes
    return extracted
