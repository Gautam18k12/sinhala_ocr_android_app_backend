# Revised hyperparam_search.py with edge case handling, comments, and logging improvements.

import os
import itertools
import pandas as pd
import numpy as np
import cv2
import json
from tqdm import tqdm

from app.utils.image_utils import preprocess_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data
)

# --- Configuration ---
TEST_DIR = "test_images"
DEBUG_DIR = "debug_output"
os.makedirs(DEBUG_DIR, exist_ok=True)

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


def sanitize(cfg: str) -> str:
    """Create a filesystem-safe identifier string for a given OCR config."""
    return cfg.replace("--", "").replace(" ", "_").replace("=", "-")


def evaluate_combo(img_path, min_conf, min_area, nms, ocr_config):
    """
    Run detection → region OCR → fallback OCR with multiple configs.
    Returns: avg_confidence, high_conf_words, total_words, text
    """
    try:
        image = preprocess_image(img_path)
    except Exception as e:
        print(f"[ERROR] Failed to read/preprocess image {img_path}: {e}")
        return -1, 0, 0, ""

    try:
        boxes = detect_text_boxes(image, min_confidence=min_conf,
                                  min_area=min_area, nms_thresh=nms)
        texts = extract_text(image, boxes)
    except Exception as e:
        print(f"[WARN] Detection failed on {img_path} | {e}")
        boxes, texts = [], []

    if not texts or all(not t.strip() for t in texts):
        try:
            fallback = fallback_ocr_with_config(image, config=ocr_config, return_data=True)
            avg, high, total = compute_confidence_from_ocr_data(fallback)
            raw_text = fallback.get("raw_text", "")
        except Exception as e:
            print(f"[WARN] Fallback OCR failed on {img_path} with config: {ocr_config} | {e}")
            return -1, 0, 0, ""
    else:
        words = sum(len(t.split()) for t in texts)
        avg, high, total = -1, 0, words
        raw_text = "\n".join(texts)

    return avg, high, total, raw_text


def main():
    images = [
        os.path.join(TEST_DIR, f)
        for f in os.listdir(TEST_DIR)
        if f.lower().endswith((".jpg", ".png"))
    ]

    if not images:
        print("❌ No valid test images found in test_images/. Supported formats: .jpg, .png")
        return

    param_grid = list(itertools.product(
        MIN_CONFIDENCE_LIST,
        MIN_AREA_LIST,
        NMS_THRESH_LIST,
        OCR_CONFIGS
    ))

    all_rows = []
    vote_counter = {}
    best_per_image = []

    for img in tqdm(images, desc="🔍 Processing images"):
        image_name = os.path.basename(img)
        best_result = {"avg_confidence": -1}
        all_configs = []

        for min_conf, min_area, nms, ocr_cfg in param_grid:
            try:
                avg, high, total, text = evaluate_combo(
                    img, min_conf, min_area, nms, ocr_cfg
                )
                cfg_id = sanitize(ocr_cfg)
                config_key = (min_conf, min_area, nms, ocr_cfg)

                all_configs.append({
                    "image": image_name,
                    "min_confidence": min_conf,
                    "min_area": min_area,
                    "nms_thresh": nms,
                    "ocr_config": ocr_cfg,
                    "avg_confidence": avg,
                    "high_conf_words": high,
                    "total_words": total,
                    "text": text
                })

                debug_txt = os.path.join(
                    DEBUG_DIR, f"{os.path.splitext(image_name)[0]}__{cfg_id}.txt"
                )
                try:
                    with open(debug_txt, "w", encoding="utf-8", errors="ignore") as f:
                        f.write(text)
                except Exception as e:
                    print(f"[ERROR] Failed to write debug OCR output: {debug_txt} | {e}")

                if avg > best_result["avg_confidence"]:
                    best_result = {
                        "image": image_name,
                        "avg_confidence": avg,
                        "high_conf_words": high,
                        "total_words": total,
                        "ocr_config": ocr_cfg,
                        "min_confidence": min_conf,
                        "min_area": min_area,
                        "nms_thresh": nms,
                        "text": text,
                        "config_key": config_key
                    }

            except Exception as e:
                print(f"[WARN] Failed config on {image_name}: {ocr_cfg} | {e}")

        key = best_result.get("config_key")
        if key:
            vote_counter[key] = vote_counter.get(key, 0) + 1

        best_per_image.append(best_result)

        best_txt = os.path.join(DEBUG_DIR, f"{image_name}__BEST.txt")
        try:
            with open(best_txt, "w", encoding="utf-8", errors="ignore") as f:
                f.write(best_result.get("text", ""))
        except Exception as e:
            print(f"[ERROR] Could not save best OCR result for {image_name} | {e}")

        drop_cols = [c for c in ["text", "config_key"] if c in best_result]
        try:
            print(f"\n✅ Best for {image_name}:")
            print(pd.DataFrame([best_result]).drop(columns=drop_cols).to_string(index=False))
        except Exception as e:
            print(f"[WARN] Could not format best result for {image_name} | {e}")

        all_rows.extend(all_configs)

    df = pd.DataFrame(all_rows)
    csv_out = os.path.join(DEBUG_DIR, "hyperparam_search_results.csv")
    try:
        df.to_csv(csv_out, index=False)
        print(f"\n📦 Full grid search results saved to {csv_out}")
    except Exception as e:
        print(f"[ERROR] Could not save full CSV output | {e}")

    sorted_votes = sorted(vote_counter.items(), key=lambda x: -x[1])
    if not sorted_votes:
        print("\n❌ No successful configs found across any image. Please check logs above.")
        return

    final_best_cfg, final_votes = sorted_votes[0]
    print("\n🏆 Final Best Config (by votes):")
    print(f"min_confidence     = {final_best_cfg[0]}")
    print(f"min_area           = {final_best_cfg[1]}")
    print(f"nms_thresh         = {final_best_cfg[2]}")
    print(f"ocr_config         = {final_best_cfg[3]}")
    print(f"Voted Best In      = {final_votes} out of {len(images)} images")

    summary_path = os.path.join(DEBUG_DIR, "final_best_config.json")
    try:
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "min_confidence": final_best_cfg[0],
                "min_area": final_best_cfg[1],
                "nms_thresh": final_best_cfg[2],
                "ocr_config": final_best_cfg[3],
                "voted_best_count": final_votes,
                "total_images": len(images)
            }, f, indent=2)
        print(f"\n📝 Final best config written to {summary_path}")
    except Exception as e:
        print(f"[ERROR] Could not write summary JSON: {e}")


if __name__ == "__main__":
    main()
