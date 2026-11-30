"""Конвеєр пошуку, генерації й перевірки джерел."""

from dataclasses import dataclass, field
import re
from time import perf_counter

from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import CONTEXT_CHUNKS, Source, build_context, retrieve
from . import llm


@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `text` — відповідь для клієнта. `found` — чи відповідь спирається на
    базу знань (після вашої перевірки, а не зі слів моделі). `sources` —
    джерела, які показуються під відповіддю. `retrieved` — фрагменти,
    які бачила модель, для налагодження: за ними видно, чия це помилка —
    пошуку чи генерації. `elapsed` — час за етапами, наприклад
    `{"retrieval": 0.04, "generation": 1.9}`. `usage` — токени запиту й
    відповіді, якщо модель викликалась.
    """

    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


MISSING = "У базі знань немає підтвердженої відповіді на це питання."


def citation_text(text: str) -> str:
    """Порівнювати вміст цитати незалежно від пробілів і Markdown."""
    return " ".join(re.sub(r"[*`]", "", text).split())


def answer(
    question: str, index: SearchIndex, keyword_index: KeywordIndex | None,
    filters: dict | None = None, *, context_limit: int = CONTEXT_CHUNKS,
) -> Answer:
    question = question.strip()
    if not question or len(question) > 4000:
        raise ValueError("Введіть питання від 1 до 4000 символів.")
    started = perf_counter()
    hits = retrieve(question, index, keyword_index, filters)
    context, shown = build_context(hits, limit=context_limit)
    elapsed = {"retrieval": round(perf_counter() - started, 4), "generation": 0}
    retrieved = [Hit(source.chunk, source.score) for source in shown]
    if not shown:
        return Answer(MISSING, False, elapsed=elapsed)
    response = llm.ask(question, context)
    elapsed["generation"] = response["elapsed"]
    result = response["result"]
    common = {"retrieved": retrieved, "model": response["model"], "elapsed": elapsed,
              "usage": response["usage"]}
    if not result["found"]:
        return Answer(MISSING, False, **common)

    source_map = {source.ref: source for source in shown}
    citations = {}
    for citation in result["citations"]:
        source = source_map.get(citation["ref"])
        quote = citation_text(citation["quote"])
        if not source or len(quote) < 5 or quote not in citation_text(source.chunk.text):
            return Answer(MISSING, False, **common)
        citations[source.ref] = source
    inline = {int(ref) for ref in re.findall(r"\[(\d+)\]", result["answer"])}
    if not citations or inline != set(citations):
        return Answer(MISSING, False, **common)
    return Answer(result["answer"], True, sources=list(citations.values()), **common)
