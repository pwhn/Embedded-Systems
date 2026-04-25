"""Standalone OCR helper for the Pi document scanner.

This module is intentionally decoupled from GP.py. It can be imported:

    from ocr import ocr_image, make_searchable_pdf

or used from the command line:

    python ocr.py extracted_1700000000.jpg
    python ocr.py extracted_1700000000.jpg --pdf scanned.pdf --txt scanned.txt

install on the Pi:
    sudo apt install tesseract-ocr
    pip install pytesseract pillow opencv-python
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

try:
    import pytesseract
    from PIL import Image
except ImportError as e:  # pragma: no cover - import-time guard
    raise SystemExit(
        "Missing dependency: install with `pip install pytesseract pillow` "
        "and `sudo apt install tesseract-ocr` on the Pi."
    ) from e


def _load_bgr(image):
    """Accept a path or a BGR numpy array; return a BGR numpy array."""
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        return img
    return image


def preprocess_for_ocr(image) -> np.ndarray:
    """Light preprocessing that usually improves Tesseract accuracy on scans.

    - Convert to grayscale
    - Denoise (bilateral filter preserves edges)
    - Adaptive threshold to handle uneven page lighting
    """
    img = _load_bgr(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
    binarized = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, blockSize=31, C=15,
    )
    return binarized


def ocr_image(image, lang: str = "eng", preprocess: bool = True) -> str:
    """Return the recognised text from an image (path or BGR ndarray)."""
    img = preprocess_for_ocr(image) if preprocess else _load_bgr(image)
    pil_img = Image.fromarray(img)
    return pytesseract.image_to_string(pil_img, lang=lang)


def make_searchable_pdf(image, output_pdf_path: str, lang: str = "eng",
                        preprocess: bool = True) -> str:
    """Produce a searchable PDF (image + invisible OCR text layer).

    Returns the output path on success.
    """
    src = preprocess_for_ocr(image) if preprocess else _load_bgr(image)
    pil_img = Image.fromarray(src)
    pdf_bytes = pytesseract.image_to_pdf_or_hocr(pil_img, lang=lang, extension="pdf")
    with open(output_pdf_path, "wb") as f:
        f.write(pdf_bytes)
    return output_pdf_path


def write_text_file(text: str, output_txt_path: str) -> str:
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    return output_txt_path


def _default_outputs(image_path: str):
    base, _ = os.path.splitext(image_path)
    return base + "_ocr.pdf", base + "_ocr.txt"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OCR a scanned document image.")
    parser.add_argument("image", help="Path to the input image (e.g. extracted_*.jpg)")
    parser.add_argument("--pdf", help="Output searchable PDF path")
    parser.add_argument("--txt", help="Output plain-text path")
    parser.add_argument("--lang", default="eng",
                        help="Tesseract language code (default: eng)")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="Skip the adaptive-threshold preprocessing step")
    args = parser.parse_args(argv)

    if not os.path.exists(args.image):
        print(f"Input image not found: {args.image}", file=sys.stderr)
        return 1

    pdf_out, txt_out = _default_outputs(args.image)
    pdf_out = args.pdf or pdf_out
    txt_out = args.txt or txt_out
    preprocess = not args.no_preprocess

    print(f"Running OCR on {args.image} (lang={args.lang}, preprocess={preprocess})")
    text = ocr_image(args.image, lang=args.lang, preprocess=preprocess)
    write_text_file(text, txt_out)
    print(f"Text written to:        {txt_out}")

    make_searchable_pdf(args.image, pdf_out, lang=args.lang, preprocess=preprocess)
    print(f"Searchable PDF written: {pdf_out}")

    char_count = len(text.strip())
    word_count = len(text.split())
    print(f"Recognised {word_count} words / {char_count} chars.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
