import cv2
import numpy as np
from PIL import Image
import os

def preprocess_image(image_path):
    """
    Finalized preprocessing based on OCR confidence benchmark.
    Steps:
      - Resize (if large)
      - Grayscale
      - CLAHE (clipLimit=3.0)
      - [❌] Sharpen (disabled)
      - [❌] Gaussian Blur (disabled)
      - Adaptive Threshold
      - Morphological Closing
    """
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    h, w = image_np.shape[:2]

    if h > 2000 or w > 2000:
        image_np = cv2.resize(image_np, (1024, 1024), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # CLAHE (adaptive local contrast)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # [❌] Optional: Sharpen (disabled)
    # sharpened = cv2.filter2D(enhanced, -1, np.array([
    #     [0, -1, 0],
    #     [-1, 5, -1],
    #     [0, -1, 0]
    # ]))

    # [❌] Optional: Gaussian Blur (disabled)
    # blurred = cv2.GaussianBlur(sharpened, (5, 5), 0)

    # Use CLAHE output directly
    img_for_thresholding = enhanced

    # Adaptive thresholding
    binary = cv2.adaptiveThreshold(
        img_for_thresholding, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11, C=2
    )

    # Morphological closing
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    os.makedirs("debug_output", exist_ok=True)
    cv2.imwrite("debug_output/debug_preprocessed.png", closed)

    return closed


def draw_boxes_on_image(image_path, boxes, texts, output_path="debug_output/debug_annotated.png"):
    """
    Draw green boxes and red OCR text on image and save to the given output_path.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"[ERROR] Could not read image at {image_path}")

    for (box, text) in zip(boxes, texts):
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, text.strip(), (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)
