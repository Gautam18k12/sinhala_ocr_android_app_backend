from app.utils.image_utils import preprocess_image, draw_boxes_on_image
from app.utils.ocr_utils import (
    detect_text_boxes,
    extract_text,
    fallback_ocr_with_config,
    compute_confidence_from_ocr_data
)
from app.utils.translation_utils import complete_text, translate_with_fallback

def run_pipeline(image_path: str) -> dict:
    try:
        img = preprocess_image(image_path)
        boxes = detect_text_boxes(img)

        if boxes:
            texts = extract_text(img, boxes)
            draw_boxes_on_image(image_path, boxes, texts)
            ocr_mode = "detector"
        else:
            cfg = "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1"
            full = fallback_ocr_with_config(img, config=cfg, return_data=True)
            texts = [full["raw_text"]]
            ocr_mode = "fallback"

        if not texts or all(not t.strip() for t in texts):
            return {"error": "No OCR result found"}

        avg, high, total = compute_confidence_from_ocr_data(full) if ocr_mode == "fallback" else (-1.0, 0, sum(len(t.split()) for t in texts))
        completed = [complete_text(t) for t in texts]
        translated = [translate_with_fallback(t) for t in completed]

        return {
            "ocr_mode": ocr_mode,
            "avg_confidence": avg,
            "high_conf_words": high,
            "boxes": boxes,
            "extracted_text": texts,
            "completed_text": completed,
            "translated_text": translated,
            "total_words": total,
            "debug_image": "debug_output/debug_annotated.png" if boxes else None
        }

    except Exception as e:
        return {"error": str(e)}
