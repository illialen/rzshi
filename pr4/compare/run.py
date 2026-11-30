"""Порівняння нечіткого, структурованого і контекстного запитів."""

import json
from pathlib import Path

from app import llm, schema
from app.provider import complete


def run(mode, question, history, rules):
    if mode == "context":
        return llm.ask(question, history, rules)
    messages = [{"role": "user", "content": f"Допоможи клієнту магазину: {question}"}]
    if mode == "structured":
        messages = [{"role": "system", "content": llm.INSTRUCTIONS},
                    {"role": "user", "content": question}]
    response = complete(messages, schema=schema.output_schema() if mode == "structured" else None)
    try:
        response["result"] = schema.validate(response["answer"])
    except ValueError:
        response["result"] = None
    return response


def main():
    here = Path(__file__).resolve().parent
    cases = json.loads((here / "requests.example.json").read_text(encoding="utf-8"))
    rules = (here.parent / "context.md").read_text(encoding="utf-8")
    dialogues = [(case["вид"], [case["текст"]]) for case in cases["звернення"]]
    dialogues += [(case["вид"], case["репліки"]) for case in cases["діалоги"]]
    rows = []
    for title, turns in dialogues:
        for mode in ("context", "structured", "vague"):
            history = []
            for question in turns:
                if mode != "context" and question != turns[-1]:
                    continue
                try:
                    response = run(mode, question, history, rules)
                except llm.LLMError as exc:
                    response = {"error": str(exc), "status": exc.status}
                rows.append({"case": title, "question": question, "mode": mode, **response})
                reply = (response.get("result") or {}).get("reply")
                history.append({"role":"user", "content":question})
                if reply:
                    history.append({"role":"assistant", "content":reply})
                print(title, mode, response.get("elapsed", response.get("status")), flush=True)
                (here / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
