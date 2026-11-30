"""Локальні нормовані ембедінги E5."""

import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі ембедінгів. Для локальної моделі — ідентифікатор на
# Hugging Face Hub; для моделі через API — назва в провайдера.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    location = os.getenv("EMBEDDING_MODEL_PATH") or MODEL_NAME
    return SentenceTransformer(location, device="cpu", trust_remote_code=False)


def embed_passages(texts: list[str]) -> np.ndarray:
    if not texts:
        raise ValueError("У колекції немає фрагментів.")
    return get_model().encode(["passage: " + text for text in texts],
                              normalize_embeddings=True, show_progress_bar=False)


def embed_query(text: str) -> np.ndarray:
    return get_model().encode("query: " + text, normalize_embeddings=True)
