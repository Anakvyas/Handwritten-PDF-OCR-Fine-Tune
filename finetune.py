import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from PIL import Image, ImageOps
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup


BASE_DIR = Path(__file__).resolve().parent
TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_REGISTRY_PATH = TRAINED_MODELS_DIR / "registry.json"
BASE_MODEL_NAME = os.getenv("TROCR_MODEL_NAME", "microsoft/trocr-base-handwritten")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "HELLO FRIEND, HOPE YOU'RE HAVING A GREAT DAY!",
    "abcdefghijklmnopqrstuvwxyz",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789 and 9876543210",
    "I saw O0 and l1 look almost the same sometimes.",
    "My email is user.demo+test123@example.com",
    "Visit https://example.org for more information.",
    "The price was $12.99 or Rs.1,250 depending on the shop.",
    "Today is 09/11/2025 and the time is 11:45 AM.",
    "My address is 221B Baker Street, London.",
    "Room 4B, Block C, Phase 2, Sector 11 is where I live.",
    "Keep calm & stay positive :)",
    "This sentence contains punctuation, commas, and dots.",
    "bdfhklt stand tall; gpqy drop below the line.",
    "Similar pairs: O0 oO 1lI iI 2Z z2 5S s5 8B b8.",
    "MixNumbersWithWordsLikeThis123 to test recognition.",
    "a^2 + b^2 = c^2 is the Pythagorean theorem.",
    "for(i = 0; i < 10; i++) { print(\"Hello\"); }",
    "Handwriting is personal; write the way you normally do.",
]


def read_model_registry() -> List[Dict]:
    if not MODEL_REGISTRY_PATH.exists():
        return []

    try:
        return json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def write_model_registry(records: Sequence[Dict]) -> None:
    MODEL_REGISTRY_PATH.write_text(json.dumps(list(records), indent=2), encoding="utf-8")


def upsert_model_record(record: Dict) -> Dict:
    records = read_model_registry()
    for index, current in enumerate(records):
        if current.get("id") == record["id"]:
            records[index] = {**current, **record}
            write_model_registry(records)
            return records[index]

    records.append(record)
    write_model_registry(records)
    return record


def list_ready_models() -> List[Dict]:
    records = [record for record in read_model_registry() if record.get("status") == "ready"]
    records.sort(key=lambda record: record.get("updated_at", ""), reverse=True)
    return records


def build_model_dropdown_choices() -> List[tuple[str, str]]:
    choices = [("Base TrOCR model", "__base__")]
    for record in list_ready_models():
        loss_text = f", loss {record['best_loss']:.4f}" if isinstance(record.get("best_loss"), (int, float)) else ""
        label = f"{record['name']} ({record['sample_count']} lines{loss_text})"
        choices.append((label, record["model_dir"]))
    return choices


def resolve_model_source(selection: str | None) -> str | None:
    if not selection or selection == "__base__":
        return None
    return selection


def default_model_choice() -> str:
    return "__base__"


def normalize_model_name(model_name: str, sample_count: int) -> str:
    cleaned = (model_name or "").strip()
    if cleaned:
        return cleaned
    return f"My Handwriting Model ({sample_count} lines)"


def summarize_uploaded_samples(file_paths: Sequence[str | None]) -> str:
    uploaded_lines = [str(index + 1) for index, path in enumerate(file_paths) if path]
    missing_lines = [str(index + 1) for index, path in enumerate(file_paths) if not path]

    summary = [f"Uploaded {len(uploaded_lines)} of {len(SAMPLE_TEXTS)} handwriting lines."]
    if uploaded_lines:
        summary.append(f"Ready lines: {', '.join(uploaded_lines)}")
    if missing_lines:
        summary.append(f"Missing lines: {', '.join(missing_lines)}")
    return "\n".join(summary)


def build_training_samples(file_paths: Sequence[str | None]) -> List[Dict[str, str]]:
    samples: List[Dict[str, str]] = []
    for index, (text, file_path) in enumerate(zip(SAMPLE_TEXTS, file_paths), start=1):
        if not file_path:
            continue
        path = Path(file_path)
        if not path.exists():
            raise ValueError(f"Uploaded file for line {index} is no longer available on disk.")
        samples.append({"line_number": str(index), "text": text, "path": str(path)})
    return samples


def resolve_huggingface_snapshot(model_name: str) -> tuple[str, bool]:
    local_path = Path(model_name).expanduser()
    if local_path.exists():
        return str(local_path), True

    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = cache_root / "snapshots"
    if not snapshots_dir.exists():
        return model_name, False

    candidates = sorted(
        (
            path
            for path in snapshots_dir.iterdir()
            if path.is_dir()
            and (path / "config.json").exists()
            and (path / "preprocessor_config.json").exists()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return str(candidates[0]), True

    return model_name, False


def load_base_model_components() -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    model_source, local_files_only = resolve_huggingface_snapshot(BASE_MODEL_NAME)
    processor = TrOCRProcessor.from_pretrained(model_source, local_files_only=local_files_only)
    model = VisionEncoderDecoderModel.from_pretrained(model_source, local_files_only=local_files_only)
    model.to(DEVICE)
    return processor, model


def prepare_line_image(image: Image.Image) -> Image.Image:
    grayscale = ImageOps.autocontrast(image.convert("L"))
    ink_mask = ImageOps.invert(grayscale).point(lambda pixel: 255 if pixel > 40 else 0)
    bbox = ink_mask.getbbox()
    if bbox is not None:
        grayscale = grayscale.crop(bbox)

    padded = ImageOps.expand(grayscale, border=24, fill=255)
    min_height = 64
    if padded.height < min_height:
        scale = min_height / padded.height
        resized_width = max(1, int(padded.width * scale))
        padded = padded.resize((resized_width, min_height), Image.Resampling.LANCZOS)

    return padded.convert("RGB")


def augment_line_image(image: Image.Image) -> Image.Image:
    augmented = image
    if random.random() < 0.15:
        augmented = augmented.rotate(random.uniform(-2.0, 2.0), fillcolor="white")
    return augmented.convert("RGB")


class HandwritingLineDataset(Dataset):
    def __init__(self, samples: Sequence[Dict[str, str]], processor: TrOCRProcessor, augment: bool = True):
        self.samples = list(samples)
        self.processor = processor
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = Image.open(sample["path"]).convert("RGB")
        image = prepare_line_image(image)
        if self.augment:
            image = augment_line_image(image)

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        tokenized = self.processor.tokenizer(
            sample["text"],
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        labels = tokenized.input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}


def iter_finetune_events(
    file_paths: Sequence[str | None],
    model_name: str,
    freeze_decoder: bool = True,
    epochs: int = 3,
    learning_rate: float = 2e-5,
) -> Iterable[Dict]:
    samples = build_training_samples(file_paths)
    if len(samples) < 3:
        raise ValueError("Upload at least 3 line images before starting fine-tuning.")

    yield {
        "type": "status",
        "message": f"Preparing {len(samples)} matched handwriting lines on {DEVICE}.",
    }

    processor, model = load_base_model_components()
    model.train()
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.bos_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    if freeze_decoder:
        for parameter in model.decoder.parameters():
            parameter.requires_grad = False
        yield {
            "type": "status",
            "message": "Decoder frozen. Fine-tuning only the encoder for handwriting style adaptation.",
        }
    else:
        yield {
            "type": "status",
            "message": "Full model fine-tuning enabled. Encoder and decoder will both update.",
        }

    dataset = HandwritingLineDataset(samples, processor, augment=True)
    batch_size = 2 if len(dataset) >= 4 else 1
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable_parameters, lr=learning_rate)
    total_steps = max(1, len(loader) * max(1, epochs))
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    run_id = datetime.now(timezone.utc).strftime("handwriting-%Y%m%d-%H%M%S")
    save_dir = TRAINED_MODELS_DIR / run_id
    save_dir.mkdir(parents=True, exist_ok=True)

    yield {
        "type": "status",
        "message": f"Training started with batch size {batch_size}, {epochs} epoch(s), learning rate {learning_rate:g}.",
    }

    best_loss = float("inf")
    global_step = 0

    for epoch in range(epochs):
        epoch_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(DEVICE) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            epoch_loss += loss.item()
            yield {
                "type": "progress",
                "epoch": epoch + 1,
                "epochs": epochs,
                "step": step,
                "steps": len(loader),
                "percent": int(global_step * 100 / total_steps),
                "loss": round(loss.item(), 4),
            }

        average_epoch_loss = epoch_loss / max(1, len(loader))
        yield {
            "type": "status",
            "message": f"Epoch {epoch + 1}/{epochs} finished with average loss {average_epoch_loss:.4f}.",
        }

        if average_epoch_loss < best_loss:
            best_loss = average_epoch_loss
            model.save_pretrained(save_dir, max_shard_size="500MB")
            processor.save_pretrained(save_dir)
            yield {
                "type": "status",
                "message": f"Saved best checkpoint to {save_dir}.",
            }

    record = upsert_model_record(
        {
            "id": run_id,
            "name": normalize_model_name(model_name, len(samples)),
            "status": "ready",
            "sample_count": len(samples),
            "base_model": BASE_MODEL_NAME,
            "device": DEVICE,
            "freeze_decoder": freeze_decoder,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "best_loss": round(best_loss, 4),
            "model_dir": str(save_dir),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    model.eval()
    yield {"type": "done", "record": record}
