import os
import cv2
from django.conf import settings
from ocr_ml_pipeline.utils.image_utils import preprocess_image, draw_boxes_on_image
from ocr_ml_pipeline.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data
)
from ocr_ml_pipeline.utils.translation_utils import complete_text, translate_with_fallback
from ocr_ml_pipeline.utils.char_segmentation import segment_characters

def run_pipeline(image_path: str) -> dict:
    results = {}
    debug_images = {}
    
    try:
        img = preprocess_image(image_path)
    except Exception as e:
        return {"error": f"Image preprocessing failed: {e}"}

    output_dir = os.path.join(settings.MEDIA_ROOT, "debug_output")
    os.makedirs(output_dir, exist_ok=True)

    # === Step 1: EAST Model Detection ===
    try:
        boxes = detect_text_boxes(img)
        if boxes:
            east_texts = extract_text(img, boxes)
            completed = [complete_text(t) for t in east_texts]
            translated = [translate_with_fallback(t) for t in completed]

            results["east"] = {
                "ocr_mode": "east",
                "boxes": boxes,
                "extracted_text": east_texts,
                "completed_text": completed,
                "translated_text": translated,
                "total_words": sum(len(t.split()) for t in east_texts),
            }

            east_out_path = os.path.join(output_dir, "east_output.jpg")
            draw_boxes_on_image(image_path, boxes, east_texts, output_path=east_out_path)
            debug_images["east"] = east_out_path
        else:
            results["east"] = {"error": "No text boxes detected by EAST."}
    except Exception as e:
        results["east"] = {"error": f"EAST exception: {e}"}

    # === Step 2: Character-level Segmentation ===
    try:
        char_imgs, char_boxes = segment_characters(img, return_boxes=True)
        if char_imgs:
            texts = []
            for c in char_imgs:
                try:
                    t = fallback_ocr_with_config(c, config="--psm 10 --oem 3 -l sin")
                    texts.append(t.strip())
                except Exception:
                    texts.append("")

            completed = [complete_text(t) for t in texts]
            translated = [translate_with_fallback(t) for t in completed]

            results["segmentation"] = {
                "ocr_mode": "segmentation",
                "boxes": char_boxes,
                "extracted_text": texts,
                "completed_text": completed,
                "translated_text": translated,
                "total_words": len(texts),
            }

            seg_out_path = os.path.join(output_dir, "segmentation_output.jpg")
            draw_boxes_on_image(image_path, char_boxes, texts, output_path=seg_out_path)
            debug_images["segmentation"] = seg_out_path
        else:
            results["segmentation"] = {"error": "No characters found."}
    except Exception as e:
        results["segmentation"] = {"error": f"Segmentation error: {e}"}

    # === Step 3: Full Image OCR Fallback ===
    try:
        cfg = "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1"
        full = fallback_ocr_with_config(img, config=cfg, return_data=True)
        raw = full.get("raw_text", "").strip()
        completed = [complete_text(raw)]
        translated = [translate_with_fallback(completed[0])]
        avg, high, total = compute_confidence_from_ocr_data(full)

        results["fallback"] = {
            "ocr_mode": "fallback",
            "extracted_text": [raw],
            "completed_text": completed,
            "translated_text": translated,
            "avg_confidence": avg,
            "high_conf_words": high,
            "total_words": total
        }
    except Exception as e:
        results["fallback"] = {"error": f"Fallback OCR failed: {e}"}

    # Attach debug image paths to results
    results["debug_images"] = debug_images
    return results
