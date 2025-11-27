#!/usr/bin/env python3
"""
pipeline.py

This script:
 - Detects the text area in each image and writes a cropped copy (cropped_<name>.jpg)
 - Converts cropped image to black & white (bw_<name>.png)
 - Calls the extraction (Ollama/Tesseract) routines to extract rows
 - Writes CSV per image with metadata as heading rows
 - Deletes the temporary BW file and moves to next image
"""

import os
import glob
import shutil
import time
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import pandas as pd
import requests
import base64

# ----------------------------
# CONFIGURATION (Hardcoded settings)
# ----------------------------
INPUT_DIR = r"C:\Users\Administrator\Desktop\OCR_Z\samples"  # CHANGE THIS: Path to input images
OUTPUT_DIR = r"C:\Users\Administrator\Desktop\OCR_Z\output"       # CHANGE THIS: Path to output directory

# Model and extraction settings
# qwen3-vl:2b
# qwen2.5vl:7b
# blaifa/Nanonets-OCR-s:latest
# richardyoung/olmocr2:7b-q8
DEFAULT_MODEL = "qwen2.5vl:7b"
DEFAULT_EXTRACTION_METHOD = "auto"  # "auto","csv","list","chunks"
EXTRACTION_METHOD = "csv"           # Options: "auto", "csv", "list", "chunks"
DETECTION_METHOD = "ocr"            # Options: "ocr", "contour", "projection", "combined"
DELETE_BW = True                    # Delete temporary BW files after processing

# Cropping settings
CROP_PADDING = 1
CROP_ADJUST = {
    'left': -70,    # Extra expand left
    'top': -70,     # Extra expand top  
    'right': -50,   # Extra expand right
    'bottom': 0   # Extra expand bottom
}

ALLOWED_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# ----------------------------
# Utility: image encoding for Ollama
# ----------------------------
def encode_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ----------------------------
# Cropping/detection (adapted headless version of your detect_text_area_improved)
# ----------------------------
def detect_text_area_headless(image_path: str,
                              padding: int = 1,
                              method: str = "ocr",
                              crop_adjust: Dict[str, int] = None,
                              min_confidence: float = -1.0) -> Tuple[Tuple[int,int,int,int], np.ndarray]:
    """
    Detect text area and return bounding box and cropped image (numpy array).
    This is a headless adaptation — it will NOT call cv2.imshow.
    Returns: ((min_x,min_y,max_x,max_y), cropped_ndarray)
    Raises ValueError if no text found.
    """
    if crop_adjust is None:
        crop_adjust = {'left': -70, 'top': 0, 'right': 0, 'bottom': 0}

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    original = image.copy()
    height, width = image.shape[:2]

    # ---- OCR-based bounding box (simple) ----
    def get_ocr_bounds(img_rgb):
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
        try:
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
        except Exception as e:
            # If pytesseract missing or fails, return None
            return None

        boxes = []
        for i, txt in enumerate(data.get('text', [])):
            txt = str(txt or "").strip()
            conf_raw = data.get('conf', [])[i] if 'conf' in data else "-1"
            try:
                conf = float(conf_raw)
            except Exception:
                conf = -1.0
            if txt and conf > min_confidence - 1e-9:
                x = int(data['left'][i])
                y = int(data['top'][i])
                w = int(data['width'][i])
                h = int(data['height'][i])
                if w > 0 and h > 0:
                    boxes.append([x, y, x + w, y + h])
        if not boxes:
            return None
        boxes = np.array(boxes)
        return (int(np.min(boxes[:, 0])), int(np.min(boxes[:, 1])),
                int(np.max(boxes[:, 2])), int(np.max(boxes[:, 3])))

    # ---- Projection-based bounding box (helpful for bottom edge) ----
    def get_projection_bounds(img_rgb):
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h_proj = np.sum(binary, axis=1)
        v_proj = np.sum(binary, axis=0)
        if np.max(h_proj) == 0 or np.max(v_proj) == 0:
            return None
        th_h = np.max(h_proj) * 0.005
        th_v = np.max(v_proj) * 0.005
        h_idx = np.where(h_proj > th_h)[0]
        v_idx = np.where(v_proj > th_v)[0]
        if len(h_idx) == 0 or len(v_idx) == 0:
            return None
        return int(v_idx[0]), int(h_idx[0]), int(v_idx[-1]), int(h_idx[-1])

    # ---- Contour-based bounding box ----
    def get_contour_bounds(img_rgb):
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 21, 10)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dil = cv2.dilate(binary, kernel, iterations=2)
        cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        # Filter small areas
        boxes = []
        for c in cnts:
            x,y,w,h = cv2.boundingRect(c)
            if w*h > 30:  # tiny threshold
                boxes.append((x,y,x+w,y+h))
        if not boxes:
            return None
        min_x = min(b[0] for b in boxes)
        min_y = min(b[1] for b in boxes)
        max_x = max(b[2] for b in boxes)
        max_y = max(b[3] for b in boxes)
        return min_x, min_y, max_x, max_y

    # Try selected methods and always include projection for bottom edge stability
    bounds_candidates = []
    if method in ('ocr', 'combined', 'ocr_enhanced'):
        try:
            import pytesseract  # local import so pipeline can still fail gracefully
            b = get_ocr_bounds(image)
            if b:
                bounds_candidates.append(b)
        except Exception:
            pass

    if method in ('projection', 'combined', 'ocr_enhanced', 'ocr'):
        b = get_projection_bounds(image)
        if b:
            bounds_candidates.append(b)

    if method in ('contour', 'combined'):
        b = get_contour_bounds(image)
        if b:
            bounds_candidates.append(b)

    # If nothing found, fallback to whole image
    if not bounds_candidates:
        # fallback: assume full page
        min_x, min_y, max_x, max_y = 0, 0, width, height
    else:
        boxes = np.array(bounds_candidates)
        min_x = int(np.min(boxes[:, 0]))
        min_y = int(np.min(boxes[:, 1]))
        max_x = int(np.max(boxes[:, 2]))
        max_y = int(np.max(boxes[:, 3]))

    # padding
    min_x = max(0, min_x - padding)
    min_y = max(0, min_y - padding)
    max_x = min(width, max_x + padding)
    max_y = min(height, max_y + padding)

    # crop_adjust convention: positive expands outward
    min_x = max(0, min_x - (crop_adjust.get('left', 0) if crop_adjust else 0))
    min_y = max(0, min_y - (crop_adjust.get('top', 0) if crop_adjust else 0))
    max_x = min(width, max_x + (crop_adjust.get('right', 0) if crop_adjust else 0))
    max_y = min(height, max_y + (crop_adjust.get('bottom', 0) if crop_adjust else 0))

    cropped = original[min_y:max_y, min_x:max_x].copy()
    bbox = (min_x, min_y, max_x, max_y)
    return bbox, cropped


# ----------------------------
# Black & white conversion (OpenCV pipeline recommended)
# ----------------------------
def convert_to_b_w_opencv_array(
    img_array: np.ndarray,
    kernel_size: int = 3,
    threshold: int = 145,
    dpi: int = 300,
    out_path: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Converts an OpenCV BGR image array to a clean black-and-white (0/255) image
    that matches the behaviour of the PIL routine you posted:

        1. Grayscale
        2. Median filter (despeckle)
        3. Global binary threshold
        4. (optional) Save with DPI metadata

    Parameters
    ----------
    img_array : np.ndarray
        Input image in BGR format (as returned by cv2.imread / cropping step).
    kernel_size : int, default 3
        Size of the median filter kernel (must be odd and >= 3).
    threshold : int, default 155
        Pixels < threshold → 0 (black), >= threshold → 255 (white).
    dpi : int, default 300
        DPI to embed in the saved file (only matters for PNG/JPEG).
    out_path : str | None
        If given, the BW image is saved here (PNG recommended).

    Returns
    -------
    bw_array : np.ndarray
        uint8 image with values 0 or 255.
    saved_path : str | None
        Path where the image was saved, or ``None`` if ``out_path`` was not supplied.
    """
    # ------------------------------------------------------------------
    # 1. Grayscale
    # ------------------------------------------------------------------
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------
    # 2. Despeckle – median filter (same as ImageFilter.MedianFilter)
    # ------------------------------------------------------------------
    k = kernel_size
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1                     # medianBlur requires odd kernel size
    gray = cv2.medianBlur(gray, k)

    # ------------------------------------------------------------------
    # 3. Global threshold → pure black & white
    # ------------------------------------------------------------------
    _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # ------------------------------------------------------------------
    # 4. Save (with DPI) – PNG is lossless, so preferred for BW
    # ------------------------------------------------------------------
    saved_path: Optional[str] = None
    if out_path:
        # PIL is the easiest way to embed DPI metadata
        pil_img = Image.fromarray(bw)
        # Pillow expects a tuple (dpi_x, dpi_y)
        pil_img.save(out_path, dpi=(dpi, dpi))
        saved_path = out_path

    return bw, saved_path


# ----------------------------
# Extraction pieces (simplified version of your Ollama-based extractor)
# We'll include the metadata extraction and csv extraction functions you shared (slimmed)
# ----------------------------
def extract_document_metadata_local(image_path: str, model: str = DEFAULT_MODEL) -> Optional[Dict]:
    """
    Uses Ollama endpoint to extract document header info.
    Expects Ollama at http://localhost:11434/api/generate and that it returns JSON with 'response' text.
    """
    try:
        b64 = encode_image_b64(image_path)
        prompt = """Extract the document header information from this payroll document.

Look at the TOP of the document and extract these details:

COMPANY: [company name]
REPORT_NO: [report number]
COMPANY_AC: [account number]
DATE: [date]
CODE: [code]
PAGE: [page number]
TITLE: [document title]
REPORT_TYPE: [report type]

Output in this exact format (one per line):"""
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 512}
        }
        resp = requests.post(url, json=payload, timeout=99999)
        resp.raise_for_status()
        result = resp.json()
        text = result.get("response", "").strip()
        if not text:
            return None
        # Parse lines key:value
        meta = {}
        for line in text.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip().lower().replace('-', '_').replace(' ', '_')
                v = v.strip()
                if v and v.lower() not in ("n/a", "none"):
                    key_map = {
                        'company': 'company_name',
                        'report_no': 'report_number',
                        'company_ac': 'company_account',
                        'date': 'document_date',
                        'code': 'code',
                        'page': 'page_number',
                        'title': 'document_title',
                        'report_type': 'report_type'
                    }
                    std = key_map.get(k.lower(), k)
                    meta[std] = v
        return meta if meta else None
    except Exception as e:
        print(f"Metadata extraction failed for {image_path}: {e}")
        return None


def extract_with_csv_format_local(image_path: str, model: str = DEFAULT_MODEL) -> Optional[List[Dict]]:
    """
    Prompt model to return CSV lines and parse them into dicts.
    """
    try:
        b64 = encode_image_b64(image_path)
        prompt = """Extract ALL employee data from this payroll table into CSV format.

Read the table row by row and output ONLY the CSV data with these columns:
Employee_Number,Name,National_Reg_No,Social_Sec_No,Year_Birth,Serial_No,Total_Wages,Total_Contribution

If unsure about a value leave it empty. Output only rows."""
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 2048}
        }
        resp = requests.post(url, json=payload, timeout=99999)
        resp.raise_for_status()
        result = resp.json()
        text = result.get("response", "").strip()
        if not text:
            return None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lower().startswith("employee")]
        data = []
        for line in lines:
            # Accept comma or pipe separators
            sep = ',' if ',' in line else ('|' if '|' in line else None)
            if not sep:
                continue
            parts = [p.strip().strip('"').strip("'") for p in line.split(sep)]
            if len(parts) >= 8:
                data.append({
                    "employee_number": parts[0],
                    "name": parts[1],
                    "national_reg_no": parts[2],
                    "social_sec_number": parts[3],
                    "year_of_birth": parts[4],
                    "serial_number": parts[5],
                    "total_wages": parts[6],
                    "total_npe_contribution": parts[7],
                })
        return data if data else None
    except Exception as e:
        print(f"Ollama CSV extraction failed for {image_path}: {e}")
        return None


# We keep a small wrapper to try multiple extraction strategies (CSV first, fallback to others)
def extract_table_from_image(image_path: str, model: str = DEFAULT_MODEL, method: str = DEFAULT_EXTRACTION_METHOD) -> Tuple[Optional[List[Dict]], Optional[Dict]]:
    """
    Returns tuple (data_list_or_None, metadata_or_None)
    """
    metadata = extract_document_metadata_local(image_path, model)  # metadata optional
    data = None
    if method in ("auto", "csv"):
        data = extract_with_csv_format_local(image_path, model)
    # (For brevity we skip list/chunk implementations here, but you can add them)
    if (not data) and method in ("auto", "list", "chunks"):
        # Fallback to attempting CSV again or list extraction if implemented
        data = extract_with_csv_format_local(image_path, model)
    return data, metadata


# ----------------------------
# CSV writer that includes metadata heading rows (as you requested)
# ----------------------------
def save_data_with_metadata_csv(data: List[Dict], csv_path: str, metadata: Optional[Dict] = None):
    """
    Write metadata as header rows (KEY:, value) then a blank line then the table header and rows.
    """
    if data is None:
        data = []

    # Build dataframe (order preferred)
    df = pd.DataFrame(data)
    preferred = [
        "employee_number", "name", "national_reg_no", "social_sec_number",
        "year_of_birth", "serial_number", "total_wages", "total_npe_contribution"
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    if not df.empty:
        df = df[cols]
    else:
        # ensure at least columns exist if no data, so CSV has header
        df = pd.DataFrame(columns=preferred)

    # Write using csv writer to keep precise control
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        # metadata block
        if metadata:
            md_order = [
                ("company_name", "COMPANY"),
                ("report_number", "REPORT_NO"),
                ("company_account", "COMPANY_AC"),
                ("document_date", "DATE"),
                ("code", "CODE"),
                ("page_number", "PAGE"),
                ("document_title", "TITLE"),
                ("report_type", "REPORT_TYPE"),
            ]
            for k, label in md_order:
                if k in metadata:
                    writer.writerow([f"{label}:", metadata[k]])
            writer.writerow([])  # blank line between heading and table

        # header
        writer.writerow(df.columns.tolist())
        # rows
        for row in df.itertuples(index=False):
            writer.writerow(list(row))

    print(f"Saved CSV: {csv_path}  (records: {len(df)})")


# ----------------------------
# Main pipeline orchestration
# ----------------------------
def process_folder():
    """
    Process all images in the input directory using hardcoded configuration
    """
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in ALLOWED_EXTS]
    if not files:
        print("No image files found in input directory.")
        return

    print(f"Found {len(files)} images. Output -> {output_dir}")
    print(f"Configuration: model={DEFAULT_MODEL}, method={EXTRACTION_METHOD}, detection={DETECTION_METHOD}, delete_bw={DELETE_BW}")
    
    for idx, file_path in enumerate(files, start=1):
        base = file_path.stem
        print("\n" + "="*60)
        print(f"[{idx}/{len(files)}] Processing {file_path.name}")
        start = time.time()
        try:
            # 1) Detect & crop
            bbox, cropped_arr = detect_text_area_headless(
                str(file_path),
                padding=CROP_PADDING,
                method=DETECTION_METHOD,
                crop_adjust=CROP_ADJUST
            )
            cropped_name = output_dir / f"cropped_{base}.jpg"
            cv2.imwrite(str(cropped_name), cropped_arr)
            print(f"  Cropped saved: {cropped_name}  bbox={bbox}")

            # 2) Convert cropped to black & white
            bw_name = output_dir / f"bw_{base}.png"
            bw_arr, saved_bw = convert_to_b_w_opencv_array(
                cropped_arr,
                kernel_size=3,      # matches your MedianFilter(size=3)
                threshold=145,      # same threshold you used
                dpi=300,            # optional, keep if you need DPI
                out_path=str(bw_name)
            )
            print(f"  B/W saved: {saved_bw}")

            # 3) Run extraction on the B/W (or on the cropped original if you prefer)
            # Using B/W ensures cleaner input to OCR/LLM vision
            # NOTE: extract_table_from_image expects a path to an image; we'll pass the B/W path
            data, metadata = extract_table_from_image(str(bw_name), model=DEFAULT_MODEL, method=EXTRACTION_METHOD)
            if data:
                print(f"  Extracted {len(data)} records")
            else:
                print("  No table data extracted")

            # 4) Save CSV per image with metadata heading
            csv_path = output_dir / f"{base}.csv"
            save_data_with_metadata_csv(data, str(csv_path), metadata)

            # 5) Delete B/W temp file if requested
            if DELETE_BW and bw_name.exists():
                try:
                    bw_name.unlink()
                    print(f"  Deleted temporary B/W: {bw_name.name}")
                except Exception as e:
                    print(f"  Could not delete temp file {bw_name}: {e}")

            elapsed = time.time() - start
            print(f"[{idx}] Done in {elapsed:.1f}s")

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")
            import traceback
            traceback.print_exc()
            # continue to next image


# ----------------------------
# Main execution
# ----------------------------
if __name__ == "__main__":
    # Simply run the pipeline with hardcoded configuration
    process_folder()