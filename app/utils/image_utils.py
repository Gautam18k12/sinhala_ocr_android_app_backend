import cv2
import numpy as np
from PIL import Image
import os

def preprocess_image(image_path):
    """
    Load → Resize if large → Grayscale → CLAHE → Sharpen → Blur → OTSU → Morphology.
    Saves debug output.
    """
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    h, w = image_np.shape[:2]

    if h > 2000 or w > 2000:
        image_np = cv2.resize(image_np, (1024, 1024), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # CLAHE (adaptive contrast enhancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Sharpening filter
    sharpened = cv2.filter2D(enhanced, -1, np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ]))

    # Blur to remove noise
    blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)

    # OTSU Thresholding
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological closing to unify text blobs
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    os.makedirs("debug_output", exist_ok=True)
    cv2.imwrite("debug_output/debug_preprocessed.png", closed)

    return closed

def draw_boxes_on_image(image_path, boxes, texts):
    """
    Annotate image with boxes and predicted text.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    for (box, text) in zip(boxes, texts):
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, text.strip(), (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255),
                    1, cv2.LINE_AA)

    cv2.imwrite("debug_output/debug_annotated.png", image)

def fallback_fixed_grid(image, grid_size=(4, 4)):
    """
    If no boxes are detected, divide image into fixed grid cells and return boxes.
    """
    h, w = image.shape[:2]
    gh, gw = grid_size
    boxes = []
    dh, dw = h // gh, w // gw

    for i in range(gh):
        for j in range(gw):
            y1 = i * dh
            y2 = h if i == gh - 1 else (i + 1) * dh
            x1 = j * dw
            x2 = w if j == gw - 1 else (j + 1) * dw
            boxes.append([x1, y1, x2, y2])

    return boxes
