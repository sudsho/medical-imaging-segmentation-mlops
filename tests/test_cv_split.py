"""Test K-fold CV split logic."""
from __future__ import annotations


def test_kfold_partitions_cover_all():
    from src.cv_split import make_kfold_splits
    items = [{"image": f"i{i}", "label": f"l{i}"} for i in range(20)]
    folds = make_kfold_splits(items, n_folds=5, seed=0)
    assert len(folds) == 5
    seen = set()
    for f in folds:
        for v in f["val"]:
            seen.add(v["image"])
    assert seen == {x["image"] for x in items}


def test_kfold_train_val_disjoint():
    from src.cv_split import make_kfold_splits
    items = [{"image": f"i{i}", "label": f"l{i}"} for i in range(15)]
    folds = make_kfold_splits(items, n_folds=3, seed=7)
    for f in folds:
        tr = {x["image"] for x in f["train"]}
        va = {x["image"] for x in f["val"]}
        assert tr.isdisjoint(va)
