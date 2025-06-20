# test_ocr_configs.py

import cv2
import pytesseract
from app.utils.image_utils import preprocess_image
import os

# Define the image path (must exist in the mounted volume)
image_path = "test_images/printed_sinhala.png"

# Run preprocess step from your existing pipeline
image = preprocess_image(image_path)

# Configs to test
psm_modes = [3, 4, 6, 11, 13]
oem_modes = [1, 3]

# Create output directory
os.makedirs("debug_output/config_logs", exist_ok=True)
log_file = "debug_output/config_logs/ocr_results.txt"

with open(log_file, "w", encoding="utf-8") as log:
    for oem in oem_modes:
        for psm in psm_modes:
            config = f"--psm {psm} --oem {oem} -l sin"
            try:
                result = pytesseract.image_to_string(image, config=config)
                log.write("=" * 50 + "\n")
                log.write(f"[CONFIG] OEM={oem}, PSM={psm}\n")
                log.write(f"[OUTPUT]\n{result.strip()}\n")
                log.write("=" * 50 + "\n\n")
                print(f"✅ Tested OEM={oem}, PSM={psm}")
            except Exception as e:
                log.write(f"[ERROR] OEM={oem}, PSM={psm} => {str(e)}\n")
                print(f"❌ Error OEM={oem}, PSM={psm}: {str(e)}")

print(f"\n📝 OCR config test results saved to: {log_file}")
