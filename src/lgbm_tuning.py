"""Hyperparameter tuning of LightGBM (section 4 of the protocol), grouped cross-validation.

Runs on the development set only (80%); the test set is never used.
Tuned on the main feature set, B2_full (nutrients + computed features + hybrid
category); the chosen settings are then reused for every ablation, so that
ablations differ only by their features.

A small grid (9 settings, 45 models) is tried, to limit the risk of choosing a
setting that is only lucky on these folds. Every setting tried is reported. The best setting is compared with
the default one using the paired bootstrap of the protocol.

Outputs: reports/lgbm_tuning_cv.txt and reports/lgbm_best_params.json.

Usage (from the repository root):
    python src/lgbm_tuning.py
"""

import json
import time

from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix, log_loss

from cv import (
    CLASSES, COMPUTED, N_SPLITS, NUTRIENTS, ROOT, SEED,
    compare, load_dev, macro_f1_from_confusion, make_folds, oof_proba,
)

REPORT = ROOT / "reports" / "lgbm_tuning_cv.txt"
BEST_PARAMS = ROOT / "reports" / "lgbm_best_params.json"
FEATURES = NUTRIENTS + COMPUTED + ["food_category"]  # B2_full

# Settings tried. The first one is LightGBM's default (100 trees, learning rate 0.1,
# 31 leaves, at least 20 products per leaf), used in reports/lgbm_ablations_cv.txt.
GRID = [
    {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20},
]
for num_leaves in [31, 63, 127]:
    for min_child_samples in [20, 100]:
        GRID.append({
            "n_estimators": 400, "learning_rate": 0.05,
            "num_leaves": num_leaves, "min_child_samples": min_child_samples,
        })
# Extension (2026-12-01): the first run's best setting was at the edge of the grid
# (127 leaves, score still rising), so the grid is extended to check where it levels off.
# min_child_samples barely mattered (20 vs 100: < 0.001), so only 20 is tried here.
for num_leaves in [255, 511]:
    GRID.append({
        "n_estimators": 400, "learning_rate": 0.05,
        "num_leaves": num_leaves, "min_child_samples": 20,
    })


def make_model(params: dict) -> LGBMClassifier:
    return LGBMClassifier(class_weight="balanced", random_state=SEED, verbose=-1, **params)


def fold_scores(y, pred, folds) -> list[float]:
    return [
        macro_f1_from_confusion(confusion_matrix(y[folds == k], pred[folds == k], labels=CLASSES))
        for k in range(N_SPLITS)
    ]


def describe(params: dict) -> str:
    return (f"trees={params['n_estimators']:<4} lr={params['learning_rate']:<5} "
            f"leaves={params['num_leaves']:<4} min_leaf={params['min_child_samples']:<4}")


def main() -> None:
    print("Loading development set...")
    df = load_dev()
    for col in ["food_group", "food_category"]:
        df[col] = df[col].astype("category")
    y = df["nova_group"].to_numpy()

    print(f"{len(df):,} products. Building {N_SPLITS} grouped folds (about a minute)...")
    folds = make_folds(df)

    results = []
    start = time.time()
    for i, params in enumerate(GRID, start=1):
        t0 = time.time()
        proba = oof_proba(make_model(params), df, FEATURES, folds)
        pred = CLASSES[proba.argmax(axis=1)]
        scores = fold_scores(y, pred, folds)
        results.append({
            "params": params,
            "proba": proba,
            "macro_f1": macro_f1_from_confusion(confusion_matrix(y, pred, labels=CLASSES)),
            "fold_min": min(scores),
            "fold_max": max(scores),
            "log_loss": log_loss(y, proba, labels=CLASSES),
            "minutes": (time.time() - t0) / 60,
        })
        print(f"[{i}/{len(GRID)}] {describe(params)} macro F1 = {results[-1]['macro_f1']:.4f} "
              f"({results[-1]['minutes']:.1f} min, total {(time.time() - start) / 60:.1f} min)")

    default, best = results[0], max(results, key=lambda r: r["macro_f1"])
    c = compare(df, best["proba"], default["proba"])
    lo, hi = c["ci"]

    table = [f"{'setting':<52}{'macro F1':>9}{'folds min-max':>16}{'log loss':>10}{'minutes':>9}"]
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        mark = "  <- best" if r is best else "  (default)" if r is default else ""
        table.append(
            f"{describe(r['params']):<52}{r['macro_f1']:>9.4f}"
            f"{f'{r['fold_min']:.3f}-{r['fold_max']:.3f}':>16}{r['log_loss']:>10.3f}"
            f"{r['minutes']:>9.1f}{mark}"
        )

    text = "\n".join([
        "LightGBM tuning - grouped cross-validation on the development set",
        "==================================================================",
        f"Development products: {len(df):,} (test set excluded, never used)",
        "Feature set: B2_full (nutrients + computed features + hybrid category)",
        f"class_weight='balanced', random_state={SEED}; same folds as the other reports.",
        "",
        *table,
        "",
        f"Best vs default (paired bootstrap on groups): {c['diff']:+.4f} "
        f"(95% CI {lo:+.4f} to {hi:+.4f}) -> {c['verdict']}",
        "",
    ])
    REPORT.write_text(text, encoding="utf-8")
    BEST_PARAMS.write_text(json.dumps(best["params"], indent=2) + "\n", encoding="utf-8")
    print()
    print(text)
    print(f"Written: {REPORT.relative_to(ROOT).as_posix()}")
    print(f"Written: {BEST_PARAMS.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()