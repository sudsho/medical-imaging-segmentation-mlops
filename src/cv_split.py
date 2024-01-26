"""K-fold cross validation splits for nnUNet-style training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict


def make_kfold_splits(items: list[dict], n_folds: int = 5, seed: int = 42) -> List[Dict[str, list]]:
    import random
    if n_folds <= 1:
        raise ValueError("n_folds must be >= 2")
    if len(items) < n_folds:
        raise ValueError(f"need >= n_folds items, got {len(items)} for {n_folds} folds")
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    fold_sz = n // n_folds
    folds = []
    for k in range(n_folds):
        start = k * fold_sz
        end = (k + 1) * fold_sz if k < n_folds - 1 else n
        val = items[start:end]
        train = items[:start] + items[end:]
        folds.append({"train": train, "val": val})
    return folds


def write_splits(folds, path: str | Path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(folds, f, indent=2)
    return p
