import os
import cv2
import numpy as np
from scipy.ndimage import interpolation as inter

def correct_skew(image, delta=1, limit=10):
    def determine_score(arr, angle):
        rotated = inter.rotate(arr, angle, reshape=False, order=0)
        hist = np.sum(rotated, axis=1)
        return np.sum((hist[1:] - hist[:-1]) ** 2)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.medianBlur(binary, 3)

    angles = np.arange(-limit, limit + delta, delta)
    scores = [determine_score(binary, a) for a in angles]
    best_angle = angles[np.argmax(scores)]

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return best_angle, rotated

def preprocess_image(image_path: str) -> np.ndarray:
    os.makedirs("debug_output", exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"[ERROR] Can't read image: {image_path}")

    cv2.imwrite("debug_output/0_original.png", img)
    if max(img.shape) > 2000:
        img = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)

    background = cv2.GaussianBlur(denoised, (15, 15), 0)
    diff = cv2.subtract(background, denoised)
    illum_corrected = cv2.add(denoised, diff)
    illum_corrected = np.clip(illum_corrected, 0, 255).astype(np.uint8)
    cv2.imwrite("debug_output/3_illum_corrected.png", illum_corrected)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(illum_corrected)
    cv2.imwrite("debug_output/4_contrast.png", contrast_enhanced)

    _, rotated = correct_skew(cv2.cvtColor(contrast_enhanced, cv2.COLOR_GRAY2BGR))
    cv2.imwrite("debug_output/5_rotated.png", rotated)

    try:
        gray_rotated = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(
            gray_rotated, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=15, C=2
        )
    except:
        print("[WARN] Adaptive threshold failed — fallback to Otsu.")
        _, binary = cv2.threshold(gray_rotated, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    cv2.imwrite("debug_output/6_binary.png", binary)

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite("debug_output/7_cleaned.png", cleaned)

    return cleaned

def draw_boxes_on_image(image_path: str, boxes: list[list[int]], texts: list[str], output_path: str = "debug_output/debug_annotated.png"):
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
