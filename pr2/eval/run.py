"""Порівняння двох порогів на відомих прикладах."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from app.detector import detect


def image_bytes(case, images):
    path = images / case["file"]
    if path.is_file():
        return path.read_bytes()
    if "url" in case:
        with urlopen(case["url"], timeout=20) as source:
            return source.read()
    image = Image.new("RGB", (320, 240), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("eval/images"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cases = json.loads((here / "cases.json").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        content = image_bytes(case, args.images)
        expected = Counter(case["expected"])
        for threshold in (0.25, 0.70):
            result = detect(content, threshold)
            observed = Counter(item["class"] for item in result["detections"])
            rows.append({"file": case["file"], "expected": expected, "observed": observed,
                         "missed": expected - observed, "extra": observed - expected, **result})
            print(case["file"], threshold, dict(observed), flush=True)
    (here / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
