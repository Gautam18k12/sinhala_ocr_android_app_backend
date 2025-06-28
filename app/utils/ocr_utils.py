import cv2
import numpy as np
import pytesseract
import torch
from typing import List, Optional
from app.utils.east_model import EAST
from craft_text_detector import Craft

# Load EAST model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
east_model = EAST().to(device)
east_model.load_state_dict(torch.load("checkpoints/east_model.pth", map_location=device)["model_state_dict"])
east_model.eval()

craft_detector = Craft(output_dir=None, crop_type="poly", cuda=False)


def detect_text_boxes(image, min_confidence=0.3, min_area=150):
    """
    Use custom PyTorch EAST model to detect text boxes; fallback to CRAFT if needed.
    """
    try:
        print("[INFO] Using custom EAST model...")
        original_h, original_w = image.shape[:2]

        # Resize input image to model's expected size (256x256)
        resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        resized = resized.astype(np.float32) / 255.0

        # Ensure 3 channels
        if len(resized.shape) == 2:
            resized = np.stack([resized] * 3, axis=-1)

        img_tensor = torch.tensor(resized, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            score, _ = east_model(img_tensor)  # Output shape: [1, 1, H, W]

        score_map = score.squeeze().cpu().numpy()  # shape: [128, 128]

        # Apply threshold to get binary map
        binary_mask = (score_map > min_confidence).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h < min_area:
                continue
            # Rescale box to original image size
            boxes.append([
                int((x / 128) * original_w),
                int((y / 128) * original_h),
                int(((x + w) / 128) * original_w),
                int(((y + h) / 128) * original_h)
            ])
        return boxes

    except Exception as e:
        print(f"[WARN] EAST model failed: {e}")
        return []



def extract_text(image: np.ndarray, boxes: List[List[int]], ocr_configs: Optional[List[str]] = None) -> List[str]:
    if ocr_configs is None:
        ocr_configs = [
            "--psm 6 --oem 3 -l sin -c preserve_interword_spaces=1",
            "--psm 11 --oem 3 -l sin",
            "--psm 6  --oem 3 -l sin",
            "--psm 4  --oem 3 -l sin"
        ]

    texts = []
    h, w = image.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(boxes):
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


def fallback_ocr_with_config(image, config="--psm 6 --oem 3 -l sin", return_data=False):
    raw = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image, config=config).strip()
    return {"data": raw, "raw_text": text} if return_data else text


def compute_confidence_from_ocr_data(ocr_dict):
    try:
        confs = [int(c) for c in ocr_dict["data"]["conf"] if c != "-1"]
        avg = round(float(np.mean(confs)), 2) if confs else -1.0
        high = sum(1 for c in confs if c >= 90)
        words = len([w for w in ocr_dict["data"]["text"] if w.strip()])
        return avg, high, words
    except:
        return -1.0, 0, 0
