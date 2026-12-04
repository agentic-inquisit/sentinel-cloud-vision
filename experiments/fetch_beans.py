"""Download a small real image-classification dataset for fine-tuning tests.

    python -m experiments.fetch_beans                 # -> data/beans
    python -m experiments.fetch_beans --per-class 60  # bigger train split

Source: the "beans" dataset (AI-Lab-Makerere/beans on the Hugging Face Hub,
MIT licence): photos of bean leaves in 3 classes: angular_leaf_spot,
bean_rust, healthy. Images come through the Hub's datasets-server rows API,
so no `datasets` install is needed. Output layout is the one
experiments.jax_train expects:

    data/beans/train/<class>/<row>.jpg   (--per-class images per class)
    data/beans/test/<class>/<row>.jpg    (the full 128-image test split)

data/ is git-ignored; re-run this to recreate it.
"""

from __future__ import annotations

import argparse
import collections
import json
import urllib.request
from pathlib import Path

DATASET = "AI-Lab-Makerere/beans"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
SPLIT_SIZES = {"train": 1034, "validation": 133, "test": 128}
ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split={split}&offset={offset}&length=100"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def fetch_split(out: Path, split: str, per_class: int) -> dict[str, int]:
    count: collections.Counter = collections.Counter()
    for offset in range(0, SPLIT_SIZES[split], 100):
        rows = json.loads(_get(ROWS_URL.format(ds=DATASET, split=split, offset=offset)))["rows"]
        for row in rows:
            label = CLASSES[row["row"]["labels"]]
            if count[label] >= per_class:
                continue
            target = out / split / label / f"{row['row_idx']}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(_get(row["row"]["image"]["src"]))
            count[label] += 1
        if all(count[c] >= per_class for c in CLASSES):
            break
    return dict(count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/beans"))
    parser.add_argument("--per-class", type=int, default=30, help="train images per class")
    args = parser.parse_args()
    print("train", fetch_split(args.out, "train", args.per_class))
    print("test ", fetch_split(args.out, "test", 10_000))


if __name__ == "__main__":
    main()
