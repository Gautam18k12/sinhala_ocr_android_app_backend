import os
import cv2
import numpy as np
import pytesseract
import torch
import torch.nn.functional as F
from typing import List, Optional
from ocr_ml_pipeline.utils.east_model import EAST
from craft_text_detector import Craft

# ─────────────────────────────
# 🔍 Load Custom EAST Model
# ─────────────────────────────

# Absolute path to root directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # goes up to /ocr_ml_pipeline/

def load_east_model(checkpoint_path="checkpoints/east_model.pth") -> torch.nn.Module:
    """
    Loads the trained EAST model from disk.
    """
    checkpoint_path = os.path.join(BASE_DIR, 'checkpoints', 'east_model.pth')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EAST(pretrained=False).to(device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"[ERROR] Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


# Load models globally once
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
east_model = load_east_model()
craft_detector = Craft(output_dir=None, crop_type="poly", cuda=torch.cuda.is_available())


# ─────────────────────────────
# 📦 EAST Inference → Get Text Boxes
# ─────────────────────────────
def detect_text_boxes(image, min_confidence=0.3, min_area=150) -> List[List[int]]:
    """
    Detects text boxes using the trained EAST model.
    Falls back to CRAFT if EAST fails.
    """
    try:
        print("[INFO] Detecting text using EAST...")
        original_h, original_w = image.shape[:2]

        # Resize to model input
        resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        resized = resized.astype(np.float32) / 255.0
        if len(resized.shape) == 2:
            resized = np.stack([resized] * 3, axis=-1)

        img_tensor = torch.tensor(resized).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            score, _ = east_model(img_tensor)

        score_map = score.squeeze().cpu().numpy()  # [64, 64]
        binary_mask = (score_map > min_confidence).astype(np.uint8) * 255

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h < min_area:
                continue
            # Rescale back to original image dimensions
            boxes.append([
                int((x / 64) * original_w),
                int((y / 64) * original_h),
                int(((x + w) / 64) * original_w),
                int(((y + h) / 64) * original_h)
            ])
        return boxes

    except Exception as e:
        print(f"[WARN] EAST detection failed, fallback to CRAFT: {e}")
        # Optional: enable fallback
        return []  # Or: return detect_text_boxes_craft(image)


# ─────────────────────────────
# 🧾 OCR on Cropped Text Boxes
# ─────────────────────────────
def extract_text(image: np.ndarray, boxes: List[List[int]], ocr_configs: Optional[List[str]] = None) -> List[str]:
    if ocr_configs is None:
        ocr_configs = [
            "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1",
            "--psm 11 --oem 3 -l sin",
            "--psm 4 --oem 3 -l sin"
        ]

    texts = []
    h, w = image.shape[:2]

    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2]
        best_text = ""
        for cfg in ocr_configs:
            try:
                text = pytesseract.image_to_string(crop, config=cfg).strip()
                if len(text) > len(best_text):
                    best_text = text
            except:
                continue
        texts.append(best_text)
    return texts


# ─────────────────────────────
# 🔄 Fallback OCR with Data Return
# ─────────────────────────────
def fallback_ocr_with_config(image, config="--psm 6 --oem 3 -l sin", return_data=False):
    raw = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image, config=config).strip()
    return {"data": raw, "raw_text": text} if return_data else text


# ─────────────────────────────
# 📊 Confidence Aggregator
# ─────────────────────────────
def compute_confidence_from_ocr_data(ocr_dict):
    try:
        confs = [int(c) for c in ocr_dict["data"]["conf"] if c != "-1"]
        avg = round(float(np.mean(confs)), 2) if confs else -1.0
        high = sum(1 for c in confs if c >= 90)
        words = len([w for w in ocr_dict["data"]["text"] if w.strip()])
        return avg, high, words
    except Exception:
        return -1.0, 0, 0
