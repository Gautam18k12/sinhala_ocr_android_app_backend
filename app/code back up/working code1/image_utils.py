# app/utils/image_utils.py
from PIL import Image
import numpy as np
import cv2

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    if image_np.shape[0] > 2000 or image_np.shape[1] > 2000:
        image_np = cv2.resize(image_np, (1024, 1024))

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # === CLAHE enhancement ===
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # === Binarization ===
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # === Morphological cleanup ===
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    cv2.imwrite("debug_output/debug_preprocessed.png", binary)
    return binary

def draw_boxes_on_image(image_path, boxes, texts):
    image = cv2.imread(image_path)
    for (box, text) in zip(boxes, texts):
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite("debug_output/debug_annotated.png", image)
