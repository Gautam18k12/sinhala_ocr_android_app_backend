# scripts/hyperparam_search_parallel.py

import os
import itertools
import pandas as pd
import numpy as np
import cv2
import json
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

from app.utils.image_utils import preprocess_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data
)

TEST_DIR = "test_images"
DEBUG_DIR = "debug_output"
os.makedirs(DEBUG_DIR, exist_ok=True)

# Grid parameters
OCR_CONFIGS = [
    "--psm 4  --oem 3 -l sin",
    "--psm 6  --oem 3 -l sin",
    "--psm 11 --oem 3 -l sin",
    "--psm 11 --oem 3 -l sin -c preserve_interword_spaces=1",
    "--psm 12 --oem 1 -l sin -c preserve_interword_spaces=1"
]
MIN_CONFIDENCE_LIST = [0.1, 0.2, 0.3, 0.4]
MIN_AREA_LIST = [300, 500, 1000]
NMS_THRESH_LIST = [0.1, 0.2, 0.4]

def sanitize(cfg: str):
    return cfg.replace("--", "").replace(" ", "_").replace("=", "-")

def evaluate_params(args):
    """
    Unpacked args for multiprocessing.
    """
    img_path, min_conf, min_area, nms, ocr_config = args
    try:
        image = preprocess_image(img_path)
        boxes = detect_text_boxes(image, min_confidence=min_conf, min_area=min_area, nms_thresh=nms)
        texts = extract_text(image, boxes)

        if not texts or all(not t.strip() for t in texts):
            fallback = fallback_ocr_with_config(image, config=ocr_config, return_data=True)
            avg, high, total = compute_confidence_from_ocr_data(fallback)
            raw_text = fallback["raw_text"]
        else:
            words = sum(len(t.split()) for t in texts)
            avg, high, total = -1, 0, words
            raw_text = "\n".join(texts)

        return {
            "image": os.path.basename(img_path),
            "min_confidence": min_conf,
            "min_area": min_area,
            "nms_thresh": nms,
            "ocr_config": ocr_config,
            "avg_confidence": avg,
            "high_conf_words": high,
            "total_words": total,
            "text": raw_text
        }

    except Exception as e:
        return {"error": str(e), "image": os.path.basename(img_path)}

def main():
    images = [os.path.join(TEST_DIR, f) for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".png"))]
    param_grid = list(itertools.product(MIN_CONFIDENCE_LIST, MIN_AREA_LIST, NMS_THRESH_LIST, OCR_CONFIGS))

    vote_counter = {}
    best_per_image = []
    all_rows = []

    for img in tqdm(images, desc="Processing Images"):
        tasks = [(img, min_conf, min_area, nms, cfg) for min_conf, min_area, nms, cfg in param_grid]

        with Pool(processes=cpu_count()) as pool:
            results = list(pool.map(evaluate_params, tasks))

        valid_results = [r for r in results if "error" not in r]
        all_rows.extend(valid_results)

        best_result = max(valid_results, key=lambda r: r["avg_confidence"] if r["avg_confidence"] != -1 else 0)
        best_per_image.append(best_result)

        # Save best OCR output
        fname = f"{best_result['image']}__BEST.txt"
        with open(os.path.join(DEBUG_DIR, fname), "w", encoding="utf-8") as f:
            f.write(best_result["text"])

        key = (best_result["min_confidence"], best_result["min_area"], best_result["nms_thresh"], best_result["ocr_config"])
        vote_counter[key] = vote_counter.get(key, 0) + 1

    # Save all combinations
    pd.DataFrame(all_rows).to_csv(os.path.join(DEBUG_DIR, "hyperparam_parallel_results.csv"), index=False)

    # 🗳️ Voting
    final_best_cfg, final_votes = sorted(vote_counter.items(), key=lambda x: -x[1])[0]
    print("\n🏆 Final Best Config:")
    print(json.dumps({
        "min_confidence": final_best_cfg[0],
        "min_area": final_best_cfg[1],
        "nms_thresh": final_best_cfg[2],
        "ocr_config": final_best_cfg[3],
        "voted_best_count": final_votes,
        "total_images": len(images)
    }, indent=2))

    with open(os.path.join(DEBUG_DIR, "final_best_config_parallel.json"), "w", encoding="utf-8") as f:
        json.dump({
            "min_confidence": final_best_cfg[0],
            "min_area": final_best_cfg[1],
            "nms_thresh": final_best_cfg[2],
            "ocr_config": final_best_cfg[3],
            "voted_best_count": final_votes,
            "total_images": len(images)
        }, f, indent=2)

if __name__ == "__main__":
    main()
