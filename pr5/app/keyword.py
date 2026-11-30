"""Ранжування BM25 за текстом і заголовками."""

import re
from rank_bm25 import BM25Okapi

from dataclasses import dataclass, field

from .documents import Chunk, passage_text
from .index import DEFAULT_TOP_K, Hit, check_filters, matches


@dataclass
class KeywordIndex:
    """Індекс для пошуку за словами. Що саме тут зберігати — вирішуєте ви."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    normalized = text.casefold().replace("’", "'").replace("ʼ", "'")
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", normalized)


def build(chunks: list[Chunk]) -> KeywordIndex:
    corpus = [tokenize(passage_text(chunk)) for chunk in chunks]
    return KeywordIndex(chunks, {"ranker": BM25Okapi(corpus) if any(corpus) else None})


def search(
    index: KeywordIndex, query: str, top_k: int = DEFAULT_TOP_K, filters: dict | None = None,
) -> list[Hit]:
    check_filters(filters)
    ranker = index.extra["ranker"]
    terms = tokenize(query)
    if not terms or ranker is None:
        return []
    scores = ranker.get_scores(terms)
    hits = [Hit(chunk, float(score)) for chunk, score in zip(index.chunks, scores)
            if score > 0 and matches(chunk, filters)]
    return sorted(hits, key=lambda hit: -hit.score)[:top_k]
