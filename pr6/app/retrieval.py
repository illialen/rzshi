"""Відбір дозволених фрагментів і збирання контексту."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, SearchIndex, check_filters, search
from .embeddings import embed_query
from .keyword import KeywordIndex

load_dotenv()

# Скільки фрагментів іде в контекст моделі й скільки токенів на них є.
# Значення — відправна точка; їхнє обґрунтування — результат вашої
# перевірки на наборі запитань, а не здогадка.
CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))


@dataclass
class Source:
    """Джерело, показане моделі й користувачеві.

    `ref` — номер, під яким фрагмент стоїть у контексті й на який модель
    посилається у відповіді. `chunk` — сам фрагмент із метаданими;
    `score` — оцінка пошуку, за якою його відібрано.
    """

    ref: int
    chunk: Chunk
    score: float


def retrieve(
    query: str, index: SearchIndex, keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> list[Hit]:
    check_filters(filters)
    enforced = {"audience": "клієнти", "status": "чинний"}
    for field, value in enforced.items():
        requested = (filters or {}).get(field)
        if requested is not None and requested.casefold().strip() != value:
            raise ValueError("Пошук доступний лише в чинних документах для клієнтів.")
    return search(index, embed_query(query), top_k=DEFAULT_TOP_K,
                  filters={**(filters or {}), **enforced})


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET,
                  limit: int = CONTEXT_CHUNKS) -> tuple[str, list[Source]]:
    blocks = []
    sources = []
    for hit in hits:
        if len(sources) >= limit:
            break
        metadata = hit.chunk.metadata
        ref = len(sources) + 1
        label = (f"[{ref}] {metadata.get('title', hit.chunk.source)}"
                 f" | {metadata.get('heading', 'Документ')} | {metadata.get('updated', 'без дати')}")
        block = f"{label}\n{hit.chunk.text}"
        cost = (len(block.encode("utf-8")) + 2) // 3 + 4
        if cost <= budget:
            sources.append(Source(ref, hit.chunk, hit.score))
            blocks.append(block)
            budget -= cost
    return "\n\n".join(blocks), sources
