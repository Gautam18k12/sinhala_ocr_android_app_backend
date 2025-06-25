import os
import cv2
import numpy as np
import pandas as pd
import itertools
from tqdm import tqdm

from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data,
)

TEST_DIR = "test_images"
DEBUG_DIR = "debug_output/preprocess_search"
os.makedirs(DEBUG_DIR, exist_ok=True)

# Parameter grid
CLAHE_CLIP_LIMITS = [1.0, 2.0, 3.0]
BLUR_KERNEL_SIZES = [0, 3, 5]  # 0 = no blur
THRESH_METHODS = ["otsu", "adaptive"]
MORPH_METHODS = ["none", "close", "open"]

# OCR fallback config (fixed)
LOCK_CONFIG = "--psm 11 --oem 3 -l sin -c preserve_interword_spaces=1"


def preprocess(image, clahe_clip, blur_ksize, thresholding, morph_op):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    sharpened = cv2.filter2D(enhanced, -1, np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ]))

    if blur_ksize > 0:
        blurred = cv2.GaussianBlur(sharpened, (blur_ksize, blur_ksize), 0)
    else:
        blurred = sharpened

    if thresholding == "otsu":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif thresholding == "adaptive":
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        raise ValueError("Invalid threshold method")

    kernel = np.ones((3, 3), np.uint8)
    if morph_op == "close":
        processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    elif morph_op == "open":
        processed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    else:
        processed = binary

    return processed


def evaluate(image_path, params):
    raw_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    h, w = raw_image.shape[:2]
    if h > 2000 or w > 2000:
        raw_image = cv2.resize(raw_image, (1024, 1024), interpolation=cv2.INTER_AREA)

    preprocessed = preprocess(
        raw_image,
        clahe_clip=params["clahe_clip"],
        blur_ksize=params["blur_ksize"],
        thresholding=params["threshold"],
        morph_op=params["morph"]
    )

    boxes = detect_text_boxes(preprocessed)
    texts = extract_text(preprocessed, boxes)

    if not texts or all(not t.strip() for t in texts):
        fallback = fallback_ocr_with_config(preprocessed, config=LOCK_CONFIG, return_data=True)
        avg_conf, high_conf, total_words = compute_confidence_from_ocr_data(fallback)
    else:
        avg_conf = -1
        high_conf = 0
        total_words = sum(len(t.split()) for t in texts)

    return avg_conf, high_conf, total_words, preprocessed, boxes


def main():
    images = [os.path.join(TEST_DIR, f)
              for f in os.listdir(TEST_DIR)
              if f.lower().endswith((".jpg", ".png"))]

    param_grid = list(itertools.product(
        CLAHE_CLIP_LIMITS, BLUR_KERNEL_SIZES, THRESH_METHODS, MORPH_METHODS
    ))

    results = []

    for img_path in tqdm(images, desc="📷 Evaluating images"):
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        for (clip, blur, thresh, morph) in param_grid:
            config = {
                "clahe_clip": clip,
                "blur_ksize": blur,
                "threshold": thresh,
                "morph": morph
            }

            try:
                avg, high, total, processed, boxes = evaluate(img_path, config)
                out_img = processed.copy()
                if boxes:
                    for (x1, y1, x2, y2) in boxes:
                        cv2.rectangle(out_img, (x1, y1), (x2, y2), (255, 0, 0), 1)

                param_id = f"{img_name}__clip{clip}_blur{blur}_{thresh}_{morph}"
                out_path = os.path.join(DEBUG_DIR, f"{param_id}.png")
                cv2.imwrite(out_path, out_img)

                results.append({
                    "image": img_name,
                    "clahe_clip": clip,
                    "blur_ksize": blur,
                    "threshold": thresh,
                    "morph": morph,
                    "avg_conf": avg,
                    "high_conf_words": high,
                    "total_words": total,
                    "output_path": out_path
                })
            except Exception as e:
                print(f"[ERROR] Failed on {img_name} with {config}: {e}")

    df = pd.DataFrame(results)
    df.to_csv("debug_output/preprocess_grid_ocr_scores.csv", index=False)
    print("\n📊 Results saved to debug_output/preprocess_grid_ocr_scores.csv")

    top = df[df.avg_conf >= 0].sort_values("avg_conf", ascending=False).head(5)
    print("\n🏆 Top 5 Configs by Average OCR Confidence:")
    print(top[[
        "image", "clahe_clip", "blur_ksize", "threshold", "morph",
        "avg_conf", "high_conf_words", "total_words", "output_path"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
