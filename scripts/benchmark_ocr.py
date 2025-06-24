import os
import cv2
import argparse
from app.utils.image_utils import preprocess_image, draw_boxes_on_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    _detect_east_boxes_on
)

def run_craft_pipeline(image_path):
    image = preprocess_image(image_path)
    boxes = detect_text_boxes(image)
    texts = extract_text(image, boxes)
    draw_boxes_on_image(image_path, boxes, texts)
    joined_text = "\n".join(texts)
    return {
        "method": "CRAFT",
        "boxes": len(boxes),
        "words": sum(len(t.split()) for t in texts),
        "text": joined_text.strip()
    }

def run_east_pipeline(image_path):
    image = preprocess_image(image_path)
    bgr = cv2.imread(image_path)
    boxes = _detect_east_boxes_on(bgr)
    texts = extract_text(image, boxes)
    draw_boxes_on_image(image_path, boxes, texts)
    joined_text = "\n".join(texts)
    return {
        "method": "EAST",
        "boxes": len(boxes),
        "words": sum(len(t.split()) for t in texts),
        "text": joined_text.strip()
    }

def run_full_tesseract(image_path, config="--psm 6 --oem 3 -l sin"):
    image = preprocess_image(image_path)
    result = fallback_ocr_with_config(image, config=config, return_data=True)
    avg_conf = result['data']
    words = len([w for w in result["data"]["text"] if w.strip()])
    return {
        "method": "Tesseract_Full",
        "boxes": 1,
        "words": words,
        "text": result["raw_text"],
        "avg_conf": avg_conf
    }

def benchmark(image_path):
    print("\n=== Running OCR Benchmark ===")
    print(f"[INFO] Image: {image_path}")

    results = []
    results.append(run_craft_pipeline(image_path))
    results.append(run_east_pipeline(image_path))
    results.append(run_full_tesseract(image_path))

    print("\n--- Benchmark Results ---")
    for res in results:
        print(f"\nMethod: {res['method']}")
        print(f"→ Detected Boxes : {res['boxes']}")
        print(f"→ Words Extracted: {res['words']}")
        print(f"→ Text Length    : {len(res['text'])}")
        if 'avg_conf' in res:
            print("→ Avg Confidence : [Full OCR]")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR Benchmark for Sinhala Inscriptions")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()
    benchmark(args.image)
