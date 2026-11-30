"""Розбір метаданих і поділ Markdown на фрагменти."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE or CHUNK_SIZE < 80:
        raise ValueError("CHUNK_SIZE має бути ≥80 та більшим за CHUNK_OVERLAP.")
    headings = list(re.finditer(r"^#{1,6}[ \t]+(.+)$", text, re.MULTILINE))
    sections = [(0, metadata.get("title", source))]
    sections.extend((m.start(), m[1].strip()) for m in headings)
    chunks = []
    for pos, (first, heading) in enumerate(sections):
        end = sections[pos + 1][0] if pos + 1 < len(sections) else len(text)
        while first < end:
            last = min(first + CHUNK_SIZE, end)
            if last < end and not text[last].isspace():
                floor = first + CHUNK_SIZE // 2
                boundary = max(text.rfind("\n", floor, last), text.rfind(" ", floor, last))
                if boundary > first:
                    last = boundary
            part = text[first:last].strip()
            if part:
                chunks.append(Chunk(part, source, {**metadata, "heading": heading}))
            if last >= end:
                break
            first = max(first + 1, last - CHUNK_OVERLAP)
            while first < last and not text[first - 1].isspace():
                first += 1
    return chunks


def passage_text(chunk: Chunk) -> str:
    label = f"{chunk.metadata.get('title', chunk.source)} — {chunk.metadata.get('heading', '')}"
    return f"{label}\n{chunk.text}"


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
