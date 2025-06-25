import os
import ntpath
from app.utils.image_utils import preprocess_image, draw_boxes_on_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text
)
from app.utils.translation_utils import complete_text, translate_with_fallback


def run_pipeline(image_path: str):
    try:
        # Step 1: Preprocess
        image = preprocess_image(image_path)
        base_name = os.path.splitext(ntpath.basename(image_path))[0]
        debug_dir = "debug_output"
        os.makedirs(debug_dir, exist_ok=True)

        # Step 2: Detection
        print("[INFO] Running CRAFT/EAST detection...")
        boxes = detect_text_boxes(image)

        if boxes:
            print(f"[DEBUG] Detected {len(boxes)} text boxes.")
            extracted_texts = extract_text(image, boxes)
            ocr_mode = "detector"

            # Save annotated image
            debug_img_path = os.path.join(debug_dir, f"{base_name}__annotated.png")
            draw_boxes_on_image(image_path, boxes, extracted_texts, output_path=debug_img_path)

            # Postprocess texts
            completed_texts = [complete_text(t) for t in extracted_texts]
            translated_texts = [translate_with_fallback(t) for t in completed_texts]
            total_words = sum(len(t.split()) for t in extracted_texts)

            return {
                "ocr_mode": ocr_mode,
                "avg_confidence": -1,            # Not available per region
                "high_conf_words": 0,            # Not available
                "boxes": boxes,
                "extracted_text": extracted_texts,
                "completed_text": completed_texts,
                "translated_text": translated_texts,
                "total_words": total_words,
                "debug_image": debug_img_path
            }

        else:
            print("[WARN] No text regions detected by CRAFT or EAST.")
            return {
                "ocr_mode": "none",
                "avg_confidence": -1,
                "high_conf_words": 0,
                "boxes": [],
                "extracted_text": [],
                "completed_text": [],
                "translated_text": [],
                "total_words": 0,
                "debug_image": None,
                "warning": "No text boxes found. Skipping OCR and translation."
            }

    except Exception as e:
        return {"error": str(e)}
