"""Прогін однакових звернень за двох температур. Запуск із папки pr3."""

import json
from pathlib import Path

from app import llm


def main():
    directory = Path(__file__).resolve().parent
    cases = json.loads((directory / "requests.example.json").read_text(encoding="utf-8"))["звернення"]
    cases.append({"вид": "порожній ввід", "текст": " "})
    context = (directory.parent / "context.md").read_text(encoding="utf-8")
    rows = []
    for case in cases:
        for temperature in (0.1, 0.9):
            try:
                result = llm.ask(case["текст"], context, temperature=temperature)
            except llm.LLMError as exc:
                result = {"status": exc.status, "error": str(exc)}
            rows.append({"case": case, "temperature": temperature, **result})
            print(case["вид"], temperature, result.get("elapsed", result.get("status")), flush=True)
            (directory / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
