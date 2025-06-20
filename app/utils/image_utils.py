# app/utils/image_utils.py

from PIL import Image
import numpy as np
import cv2

def preprocess_image(image_path):
    """
    1. Load & downscale large images to 1024×1024.
    2. Grayscale → CLAHE (contrast) → Sharpen → Blur → OTSU threshold → Morph close.
    3. Save a debug binary at debug_output/debug_preprocessed.png.
    """
    # --- Load & optional resize ---
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    h, w = image_np.shape[:2]
    if h > 2000 or w > 2000:
        image_np = cv2.resize(image_np, (1024, 1024), interpolation=cv2.INTER_AREA)

    # --- Grayscale ---
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # --- 1) CLAHE for local contrast enhancement ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)

    # --- 2) Mild sharpening kernel to boost edges ---
    sharpen_kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(clahe_img, -1, sharpen_kernel)

    # --- 3) Gaussian blur to suppress CLAHE/sharpen artifacts ---
    blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)

    # --- 4) Binarize via OTSU ---
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # --- 5) Morphological closing to unify text blobs ---
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # --- Write debug output ---
    cv2.imwrite("debug_output/debug_preprocessed.png", closed)

    return closed


def draw_boxes_on_image(image_path, boxes, texts):
    """
    Annotate original image with green boxes + red text labels.
    """
    image = cv2.imread(image_path)
    for (box, text) in zip(boxes, texts):
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2),
                      color=(0, 255, 0), thickness=2)
        cv2.putText(image, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite("debug_output/debug_annotated.png", image)
