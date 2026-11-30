"""Зберігає фактичні відповіді й контекст двох прогонів."""

import json
from pathlib import Path

from app import index, keyword, rag
from app.main import answer_to_dict
from app.provider import LLMError


def main():
    here = Path(__file__).resolve().parent
    cases = json.loads((here / "questions.json").read_text(encoding="utf-8"))
    db = index.load()
    words = keyword.build(db.chunks)
    rows = []
    for case in cases:
        for limit in (4, 2):
            try:
                response = answer_to_dict(rag.answer(case["питання"], db, words, case.get("фільтр"),
                                                    context_limit=limit))
            except LLMError as exc:
                response = {"status": exc.status, "error": str(exc)}
            expected = set(case["очікувані_документи"])
            visible = {hit["source"] for hit in response.get("retrieved", [])}
            if "error" in response or response.get("found") != case["очікується_відповідь"]:
                failure = "retrieval" if expected.difference(visible) else "generation"
            elif expected.difference(visible):
                failure = "retrieval"
            else:
                failure = None
            rows.append({"case": case, "context_limit": limit, "missing_documents": sorted(expected - visible),
                         "automatic_failure": failure, **response})
            print(case["вид"], limit, response.get("found", response.get("error")), failure, flush=True)
            (here / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
