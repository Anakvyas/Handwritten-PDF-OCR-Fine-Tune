import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import fitz
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from vision import extract_text_with_google_vision, resolve_google_vision_credentials


TROCR_MODEL_NAME = os.getenv("TROCR_MODEL_NAME", "microsoft/trocr-base-handwritten")
IMAGE_DPI = int(os.getenv("PDF_RENDER_DPI", "300"))
TROCR_RENDER_DPI = int(os.getenv("TROCR_RENDER_DPI", "400"))

_trocr_model_cache: Dict[str, Tuple[TrOCRProcessor, VisionEncoderDecoderModel]] = {}


def get_trocr_model(model_source: str | None = None) -> Tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    resolved_source = model_source or TROCR_MODEL_NAME
    local_path = Path(resolved_source).expanduser()
    cache_key = str(local_path.resolve()) if local_path.exists() else resolved_source

    cached = _trocr_model_cache.get(cache_key)
    if cached is not None:
        return cached

    local_files_only = local_path.exists()
    print(f"Loading TrOCR model: {cache_key}")
    processor = TrOCRProcessor.from_pretrained(resolved_source, local_files_only=local_files_only)
    model = VisionEncoderDecoderModel.from_pretrained(resolved_source, local_files_only=local_files_only)
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
        print("TrOCR model moved to CUDA")
    else:
        print("TrOCR model running on CPU")

    _trocr_model_cache[cache_key] = (processor, model)
    return processor, model


def render_pdf_pages(pdf_path: str, dpi: int = IMAGE_DPI) -> List[Image.Image]:
    pages: List[Image.Image] = []
    pdf = fitz.open(pdf_path)
    try:
        total_pages = len(pdf)
        for index, page in enumerate(pdf, start=1):
            print(f"Loading page {index}/{total_pages}")
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            pages.append(image)
    finally:
        pdf.close()
    return pages


def transcribe_with_trocr(image: Image.Image, model_source: str | None = None) -> str:
    processor, model = get_trocr_model(model_source)
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    if torch.cuda.is_available():
        pixel_values = pixel_values.to("cuda")

    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def split_page_into_lines(image: Image.Image) -> List[Image.Image]:
    grayscale = ImageOps.autocontrast(image.convert("L"))
    image_array = np.array(grayscale)
    threshold = max(100, min(200, int(image_array.mean() * 0.82)))
    ink_mask = image_array < threshold

    min_row_ink = max(12, ink_mask.shape[1] // 70)
    max_gap = max(8, ink_mask.shape[0] // 160)
    min_height = max(24, ink_mask.shape[0] // 110)
    vertical_padding = max(10, ink_mask.shape[0] // 170)
    horizontal_padding = max(18, ink_mask.shape[1] // 65)
    min_column_ink = max(6, ink_mask.shape[0] // 120)

    line_ranges: List[Tuple[int, int]] = []
    start = None
    gap = 0

    for row_index, ink_pixels in enumerate(ink_mask.sum(axis=1)):
        if ink_pixels >= min_row_ink:
            if start is None:
                start = row_index
            gap = 0
            continue

        if start is None:
            continue

        gap += 1
        if gap > max_gap:
            end = row_index - gap
            if end - start + 1 >= min_height:
                line_ranges.append((start, end))
            start = None
            gap = 0

    if start is not None:
        end = ink_mask.shape[0] - 1
        if end - start + 1 >= min_height:
            line_ranges.append((start, end))

    if not line_ranges:
        return [image]

    line_images: List[Image.Image] = []
    for top, bottom in line_ranges:
        segment_mask = ink_mask[top : bottom + 1, :]
        column_ink = segment_mask.sum(axis=0)
        active_columns = np.where(column_ink >= min_column_ink)[0]
        if active_columns.size == 0:
            continue

        left = max(0, int(active_columns[0]) - horizontal_padding)
        right = min(image.width, int(active_columns[-1]) + horizontal_padding + 1)
        crop_top = max(0, top - vertical_padding)
        crop_bottom = min(image.height, bottom + vertical_padding + 1)
        line_image = image.crop((left, crop_top, right, crop_bottom))
        if line_image.width < 80 or line_image.height < 20:
            continue
        line_images.append(line_image)

    return line_images or [image]


def preprocess_line_image(image: Image.Image) -> Image.Image:
    grayscale = ImageOps.autocontrast(image.convert("L"))
    padded = ImageOps.expand(grayscale, border=20, fill=255)

    min_height = 64
    if padded.height < min_height:
        scale = min_height / padded.height
        new_size = (max(1, int(padded.width * scale)), min_height)
        padded = padded.resize(new_size, Image.Resampling.LANCZOS)

    return padded.convert("RGB")


def normalize_ocr_whitespace(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        cleaned = re.sub(r"\s+", " ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def is_noise_text(text: str) -> bool:
    candidate = re.sub(r"\s+", " ", text).strip()
    if not candidate:
        return True

    alnum = re.sub(r"[^A-Za-z0-9]", "", candidate)
    letters = sum(char.isalpha() for char in alnum)
    digits = sum(char.isdigit() for char in alnum)

    if len(alnum) <= 2 and digits > 0:
        return True
    if re.fullmatch(r"[01](?:\s+[01])+", candidate):
        return True
    if digits > 0 and letters == 0 and len(alnum) <= 6:
        return True
    if len(candidate) <= 3 and letters == 0:
        return True

    return False


def transcribe_page_with_trocr(image: Image.Image, model_source: str | None = None) -> str:
    lines = split_page_into_lines(image)
    line_texts: List[str] = []

    for line_index, line_image in enumerate(lines, start=1):
        print(f"  TrOCR line {line_index}/{len(lines)}")
        preprocessed_line = preprocess_line_image(line_image)
        text = normalize_ocr_whitespace(transcribe_with_trocr(preprocessed_line, model_source))
        if not is_noise_text(text):
            line_texts.append(text)

    return "\n".join(line_texts).strip()


def transcribe_pdf_pages(
    pdf_path: str,
    engine: str,
    vision_json_path: str | None = None,
    trocr_model_source: str | None = None,
) -> Tuple[str, List[List[str]], str]:
    if engine == "Vision":
        credentials_path = resolve_google_vision_credentials(vision_json_path)
        if credentials_path is None:
            raise RuntimeError(
                "Google Vision credentials were not found. Set GOOGLE_APPLICATION_CREDENTIALS "
                "or provide the JSON file path."
            )
        print(f"Using Google Vision credentials: {credentials_path}")

    render_dpi = TROCR_RENDER_DPI if engine == "TrOCR" else IMAGE_DPI
    pages = render_pdf_pages(pdf_path, dpi=render_dpi)
    if not pages:
        raise RuntimeError("The PDF has no pages to process.")

    total_pages = len(pages)
    page_rows: List[List[str]] = []
    combined_parts: List[str] = []

    for index, page_image in enumerate(pages, start=1):
        print(f"Processing page {index}/{total_pages} with {engine}")
        if engine == "TrOCR":
            text = transcribe_page_with_trocr(page_image, trocr_model_source)
        else:
            text = extract_text_with_google_vision(page_image, vision_json_path)

        cleaned_text = text.strip()
        page_rows.append([str(index), cleaned_text])
        combined_parts.append(f"Page {index}\n{cleaned_text or '[No text detected]'}")

    combined_text = "\n\n".join(combined_parts).strip()
    status = f"Finished {total_pages} page(s) with {engine}."
    return combined_text, page_rows, status
