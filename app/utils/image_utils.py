import os
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import interpolation as inter


def correct_skew(image, delta=1, limit=5, angle_thresh=0.5):
    """
    Detect and correct skew if angle exceeds threshold.
    """
    def determine_score(arr, angle):
        data = inter.rotate(arr, angle, reshape=False, order=0)
        histogram = np.sum(data, axis=1)
        return np.sum((histogram[1:] - histogram[:-1]) ** 2)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    angles = np.arange(-limit, limit + delta, delta)
    scores = [determine_score(thresh, a) for a in angles]
    best_angle = angles[np.argmax(scores)]

    if abs(best_angle) < angle_thresh:
        return 0, image  # skip rotation

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return best_angle, rotated


def preprocess_image(image_path: str) -> np.ndarray:
    os.makedirs("debug_output", exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    if max(img.shape[:2]) > 2000:
        img = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA)

    angle, rotated = correct_skew(img)
    cv2.imwrite("debug_output/1_rotated.png", rotated)

    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    enhanced = clahe.apply(gray)
    cv2.imwrite("debug_output/2_enhanced.png", enhanced)

    denoised = cv2.medianBlur(enhanced, 5)
    cv2.imwrite("debug_output/3_denoised.png", denoised)

    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Better for varying lighting
        cv2.THRESH_BINARY_INV,           # Invert for OCR (text=white)
        blockSize=41,                    # Larger window
        C=7                              # More conservative thresholding
    )

    cv2.imwrite("debug_output/4_binary.png", binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cv2.imwrite("debug_output/5_cleaned.png", cleaned)

    return cleaned


def draw_boxes_on_image(image_path, boxes, texts, output_path="debug_output/debug_annotated.png"):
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
