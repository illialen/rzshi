"""Сторінка та маршрути FastAPI."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import llm

app = FastAPI(title="Помічник служби підтримки — ПР4")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"


class Turn(BaseModel):
    """Одна репліка розмови: `user` — клієнт, `assistant` — помічник."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    """Те, що надсилає сторінка: нове повідомлення й розмову до нього.

    Історію сторінка веде сама і надсилає з кожним запитом — це
    найпростіший спосіб, за якого сервер не зберігає стану. Чи довіряти
    такій історії, чи вести власну на сервері — рішення з розділу 2
    практичної роботи. Каркас лише передає її далі.
    """

    message: str
    history: list[Turn] = Field(default_factory=list, max_length=60)


def load_context() -> str:
    """Прочитати правила організації, на підставі яких відповідає модель.

    Контекст — це дані застосунку, а не знання моделі. Він живе окремим
    файлом і передається в запит разом з історією та зверненням.
    """
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку діалогу."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    try:
        history = [turn.model_dump() for turn in payload.history]
        return llm.ask(payload.message, history, load_context())
    except llm.LLMError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except (OSError, UnicodeError) as exc:
        raise HTTPException(503, "Не вдалося прочитати правила магазину.") from exc
