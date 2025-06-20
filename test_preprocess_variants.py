# test_preprocess_variants.py

import cv2
import pytesseract
import os
import numpy as np
from PIL import Image

# Input image path (inscription-style)
image_path = "test_images/inscription_sample.png"
image_orig = cv2.imread(image_path)

# OCR config for inscriptions
ocr_config = "--psm 11 --oem 1 -l sin -c preserve_interword_spaces=1"

# Define preprocessing strategies
strategies = [
    ("grayscale", lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)),
    ("otsu", lambda img: cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
    ("adaptive", lambda img: cv2.adaptiveThreshold(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 10)),
    ("gaussian_blur", lambda img: cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)),
    ("morph_close", lambda img: cv2.morphologyEx(
        cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
]

# Output folder
output_folder = "debug_output/preprocess_logs"
os.makedirs(output_folder, exist_ok=True)
log_file_path = os.path.join(output_folder, "preprocess_results.txt")

with open(log_file_path, "w", encoding="utf-8") as log:
    for name, strategy in strategies:
        try:
            processed = strategy(image_orig)
            image_save_path = os.path.join(output_folder, f"pre_{name}.png")
            cv2.imwrite(image_save_path, processed)

            result = pytesseract.image_to_string(processed, config=ocr_config)
            log.write(f"====== {name} ======\n")
            log.write(f"[OUTPUT]\n{result.strip()}\n\n")
            print(f"✅ Processed: {name}")
        except Exception as e:
            log.write(f"[ERROR] {name}: {str(e)}\n")
            print(f"❌ Error in: {name}")

print(f"\n📝 All outputs saved to: {log_file_path}")
