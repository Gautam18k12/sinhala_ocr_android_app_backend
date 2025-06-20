# app/pipeline.py

from app.utils.image_utils import preprocess_image, draw_boxes_on_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data
)
from app.utils.translation_utils import complete_text, translate_with_fallback

def run_pipeline(image_path: str):
    try:
        image = preprocess_image(image_path)

        print("[INFO] Running EAST text region detector...")
        boxes = detect_text_boxes(image)

        if boxes:
            print(f"[DEBUG] EAST found {len(boxes)} boxes.")
            extracted_texts = extract_text(image, boxes)
            ocr_mode = "east"
            draw_boxes_on_image(image_path, boxes, extracted_texts)
        else:
            print("[WARN] EAST found no boxes. Falling back to full image OCR.")
            extracted_texts = []
            ocr_mode = "full"

        if not extracted_texts or all(t.strip() == "" for t in extracted_texts):
            print("[INFO] Running full-image OCR fallback...")
            config = "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1"
            full_ocr = fallback_ocr_with_config(image, config=config, return_data=True)

            avg_conf, high_conf, total_words = compute_confidence_from_ocr_data(full_ocr)
            extracted_texts = [full_ocr["raw_text"]]
            ocr_mode = "full-fallback"
        else:
            avg_conf = -1
            high_conf = 0
            total_words = sum(len(t.split()) for t in extracted_texts)

        print("[DEBUG] Extracted Text:", extracted_texts)

        completed_texts = [complete_text(t) for t in extracted_texts]
        print("[DEBUG] Completed Text:", completed_texts)

        translated_texts = [translate_with_fallback(t) for t in completed_texts]
        print("[DEBUG] Translated Text:", translated_texts)

        return {
            "ocr_mode": ocr_mode,
            "avg_confidence": avg_conf,
            "high_conf_words": high_conf,
            "boxes": boxes,
            "extracted_text": extracted_texts,
            "completed_text": completed_texts,
            "translated_text": translated_texts,
            "total_words": total_words,
            "debug_image": "debug_output/debug_annotated.png" if boxes else None
        }

    except Exception as e:
        return {"error": str(e)}
