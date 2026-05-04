import io
import os
from pathlib import Path
from typing import Optional

from google.cloud import vision
from google.oauth2 import service_account
from PIL import Image


_vision_client = None
_vision_client_path = None


def resolve_google_vision_credentials(configured_path: Optional[str] = None) -> Optional[Path]:
    candidates = [
        configured_path,
        os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
        os.getenv("GOOGLE_VISION_CREDENTIALS_PATH"),
        Path(__file__).resolve().parent / "fourth-amp-476617-j8-f7a43bf7a0c0.json",
    ]

    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()

    return None


def get_google_vision_client(configured_path: Optional[str] = None):
    global _vision_client, _vision_client_path

    credentials_path = resolve_google_vision_credentials(configured_path)
    if credentials_path is None:
        return None

    if _vision_client is not None and _vision_client_path == str(credentials_path):
        return _vision_client

    credentials = service_account.Credentials.from_service_account_file(str(credentials_path))
    _vision_client = vision.ImageAnnotatorClient(credentials=credentials)
    _vision_client_path = str(credentials_path)
    return _vision_client


def pil_image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def extract_text_with_google_vision(image: Image.Image, configured_path: Optional[str] = None) -> str:
    client = get_google_vision_client(configured_path)
    if client is None:
        raise RuntimeError(
            "Google Vision credentials were not found. Set GOOGLE_APPLICATION_CREDENTIALS "
            "or provide a JSON path."
        )

    response = client.document_text_detection(
        image=vision.Image(content=pil_image_to_png_bytes(image))
    )
    if response.error.message:
        raise RuntimeError(f"Google Vision OCR failed: {response.error.message}")

    annotation = response.full_text_annotation
    if annotation and annotation.text:
        return annotation.text.strip()

    if response.text_annotations:
        return response.text_annotations[0].description.strip()

    return ""
