"""Локальна детекція об'єктів за допомогою YOLOv8n."""

from io import BytesIO
import logging
from threading import Lock
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25
MODEL_LOCK = Lock()
_model = None


class DetectionError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def load_model():
    from ultralytics import YOLO

    return YOLO(WEIGHTS)


def detect(image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE):
    if not image_bytes:
        raise DetectionError(400, "Файл порожній.")
    if not 0.01 <= confidence <= 1:
        raise DetectionError(400, "Поріг має бути в межах 0,01–1.")
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.width * source.height > 25_000_000:
                raise DetectionError(413, "Зображення перевищує 25 мегапікселів.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise DetectionError(415, "Завантажте справне зображення.") from exc

    global _model
    try:
        with MODEL_LOCK:
            if _model is None:
                _model = load_model()
            started = perf_counter()
            result = _model.predict(image, device="cpu", conf=confidence, verbose=False)[0]
            elapsed_ms = round((perf_counter() - started) * 1000, 2)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).exception("Не вдалося виконати детекцію")
        raise DetectionError(503, "Детектор недоступний. Перевірте середовище й ваги моделі.") from exc

    detections = [
        {"class": result.names[int(label)], "confidence": round(score, 4),
         "box": [round(value, 2) for value in coordinates]}
        for coordinates, score, label in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.conf.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
        )
    ]
    return {"detections": detections, "count": len(detections), "elapsed_ms": elapsed_ms,
            "width": image.width, "height": image.height, "confidence": confidence}
