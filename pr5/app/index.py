"""Персистентний векторний індекс і косинусний пошук."""

import os
import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори:
    без неї індекс, збудований однією моделлю, мовчки шукатиме векторами
    іншої.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


FILTER_KEYS = {"title", "heading", "category", "product", "audience", "updated", "status"}


def check_filters(filters: dict | None) -> None:
    for key, value in (filters or {}).items():
        if key not in FILTER_KEYS:
            raise ValueError(f"Невідомий фільтр: {key}.")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Фільтр {key} має містити текст.")


def matches(chunk: Chunk, filters: dict | None) -> bool:
    return all(chunk.metadata.get(key, "").casefold() == value.strip().casefold()
               for key, value in (filters or {}).items())


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    vectors = np.asarray(vectors, dtype=np.float32)
    if (not chunks or vectors.ndim != 2 or vectors.shape[0] != len(chunks)
            or not vectors.shape[1] or not np.isfinite(vectors).all()):
        raise ValueError("Кількість або форма векторів не відповідає фрагментам.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Індекс містить нульові вектори.")
    return SearchIndex(chunks, vectors / norms, model_name)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"version": 1, "model": index.model_name,
                           "chunks": [asdict(chunk) for chunk in index.chunks]}, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(dir=path, suffix=".npz", delete=False) as temporary:
        file = Path(temporary.name)
    try:
        np.savez_compressed(file, vectors=index.vectors, metadata=np.array(metadata))
        file.replace(path / "search.npz")
    finally:
        file.unlink(missing_ok=True)


def load(path: Path = INDEX_DIR) -> SearchIndex:
    with np.load(path / "search.npz", allow_pickle=False) as stored:
        data = json.loads(stored["metadata"].item())
        if data["version"] != 1:
            raise ValueError("Версія індексу змінилася. Побудуйте його знову.")
        return build([Chunk(**row) for row in data["chunks"]], stored["vectors"], data["model"])


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    check_filters(filters)
    candidates = [pos for pos, chunk in enumerate(index.chunks) if matches(chunk, filters)]
    if not candidates:
        return []
    vector = np.asarray(query_vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.shape != (index.vectors.shape[1],) or not np.isfinite(norm) or not norm:
        raise ValueError("Вектор запиту не збігається з індексом.")
    scores = (index.vectors[candidates] @ (vector / norm)).clip(-1, 1)
    ordered = sorted(zip(candidates, scores), key=lambda pair: -pair[1])
    return [Hit(index.chunks[pos], float(score)) for pos, score in ordered
            if threshold is None or score >= threshold][:top_k]
