# benchmark_ocr_pipelines.py (EAST as primary)

import os
import cv2
import numpy as np
import pandas as pd
import pytesseract
from glob import glob
from app.utils.ocr_utils import (
    detect_east_boxes,
    detect_contour_boxes,
    extract_text
)

# === Paths ===
image_folder = "test_images"
output_dir = "debug_output/benchmark_logs"
os.makedirs(output_dir, exist_ok=True)

# === Preprocessing strategies ===
preprocess_strategies = {
    "grayscale": lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
    "otsu": lambda img: cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    "adaptive": lambda img: cv2.adaptiveThreshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 10),
    "gaussian_blur": lambda img: cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0),
    "morph_close": lambda img: cv2.morphologyEx(cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
}

results = []
image_paths = glob(os.path.join(image_folder, "*.jpg")) + glob(os.path.join(image_folder, "*.png"))

for image_path in image_paths:
    original = cv2.imread(image_path)
    filename = os.path.basename(image_path)

    for prep_name, prep_fn in preprocess_strategies.items():
        try:
            processed = prep_fn(original)

            # === MODE A: Full Image OCR ===
            try:
                config = "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1"
                data = pytesseract.image_to_data(processed, config=config, output_type=pytesseract.Output.DICT)
                words = [w for w in data['text'] if w.strip() != '']
                confs = [int(c) for c in data['conf'] if c != '-1']
                avg_conf = np.mean(confs) if confs else 0
                high_conf_words = sum(c >= 90 for c in confs)

                results.append({
                    "image": filename,
                    "preprocessing": prep_name,
                    "mode": "full",
                    "avg_confidence": round(avg_conf, 2),
                    "high_conf_words": high_conf_words,
                    "total_words": len(words)
                })
            except Exception as e:
                print(f"❌ Full image OCR failed: {e}")

            # === MODE B: EAST + region OCR ===
            try:
                boxes = detect_east_boxes(processed)
                if not boxes:
                    boxes = detect_contour_boxes(processed)

                texts = extract_text(processed, boxes)
                all_text = " ".join(texts)
                total_words = all_text.split()
                conf_words = sum(len(t) > 3 for t in total_words)  # crude proxy

                results.append({
                    "image": filename,
                    "preprocessing": prep_name,
                    "mode": "east+fallback",
                    "avg_confidence": -1,  # Not measurable in region OCR directly
                    "high_conf_words": conf_words,
                    "total_words": len(total_words)
                })
            except Exception as e:
                print(f"❌ EAST region OCR failed: {e}")

        except Exception as e:
            print(f"❌ Preprocessing failed for {filename} with {prep_name}: {e}")

# === Save benchmark
df = pd.DataFrame(results)
csv_path = os.path.join(output_dir, "ocr_dual_benchmark.csv")
df.to_csv(csv_path, index=False)
print(f"\n✅ Benchmark completed. Results saved to: {csv_path}")
