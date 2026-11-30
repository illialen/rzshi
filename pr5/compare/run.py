"""Порівняння видачі та підбір порога на розміченому наборі."""

import json
from pathlib import Path
from time import perf_counter

from app import documents, embeddings, index, keyword


def describe(hits, expected, elapsed):
    position = next((i for i, hit in enumerate(hits, 1) if hit.chunk.source == expected), None)
    return {"rank": position, "elapsed_ms": round(elapsed * 1000, 3),
            "first": hits[0].chunk.source if hits else None, "score": hits[0].score if hits else None}


def score(cases, database):
    lexical = keyword.build(database.chunks)
    rows = []
    for case in cases:
        query, expected = case["запит"], case["очікуваний_документ"]
        filters = case.get("фільтр")
        start = perf_counter()
        vector = embeddings.embed_query(query)
        dense = index.search(database, vector, top_k=len(database), filters=filters, threshold=None)
        semantic = describe(dense, expected, perf_counter() - start)
        start = perf_counter()
        lexical_hits = keyword.search(lexical, query, top_k=len(database), filters=filters)
        bm25 = describe(lexical_hits, expected, perf_counter() - start)
        rows.append({"query": query, "expected": expected, "filters": filters, "semantic": semantic, "keyword": bm25})
    return rows


def summarize(rows):
    positives = [row for row in rows if row["expected"]]
    return {method: {f"hit@{k}": sum(0 < (row[method]["rank"] or 0) <= k for row in positives) / len(positives)
                     for k in (1, 3)} for method in ("semantic", "keyword")}


def recommend_threshold(rows):
    scored = [(row["semantic"]["score"], bool(row["expected"])) for row in rows
              if row["semantic"]["score"] is not None]
    scores = sorted({value for value, _ in scored})
    candidates = [0.0, 1.0, *((a+b)/2 for a,b in zip(scores,scores[1:]))]
    positives = sum(expected for _,expected in scored)
    negatives = len(scored) - positives
    def accuracy(threshold):
        return (sum(value >= threshold and exp for value, exp in scored) / positives
                + sum(value < threshold and not exp for value, exp in scored) / negatives) / 2
    best = max(candidates, key=accuracy)
    return {"value": round(best, 6), "balanced_accuracy": round(accuracy(best), 4),
            "rejected_in_scope": sum(value < best and exp for value, exp in scored),
            "accepted_out_of_scope": sum(value >= best and not exp for value,exp in scored)}


def main():
    here = Path(__file__).resolve().parent
    cases = json.loads((here / "queries.json").read_text(encoding="utf-8"))
    base = score(cases, index.load())
    documents.CHUNK_SIZE += 200
    larger = documents.load_chunks()
    alternate = score(cases, index.build(larger, embeddings.embed_passages(
        [documents.passage_text(chunk) for chunk in larger]), embeddings.MODEL_NAME))
    results = {"model": embeddings.MODEL_NAME, "threshold": recommend_threshold(base),
               "base": summarize(base), "larger_chunks": summarize(alternate), "cases": base, "variant_cases": alternate}
    (here / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in results.items() if not key.endswith("cases")}, flush=True)


if __name__ == "__main__":
    main()
