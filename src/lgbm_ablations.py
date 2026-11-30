"""LightGBM ablations of the evaluation protocol (section 4), in grouped cross-validation.

Runs on the development set only (80%); the test set is never used.
Six feature sets, all with LightGBM default hyperparameters (tuning comes later)
and class_weight="balanced":
    A   = nutrients only          B1 = A + food group (12)    B2 = A + food category (43)
    _raw  = without computed features,   _full = with computed features

Then paired comparisons with the decision rule of section 3 (X beats Y if the
95% bootstrap interval of the difference in macro F1 excludes 0).
Requires the baselines' predictions: run src/baselines.py first.

Outputs: reports/lgbm_ablations_cv.txt and data/predictions/oof_lgbm_<set>.parquet.

Usage (from the repository root):
    python src/lgbm_ablations.py
"""

import pandas as pd
from lightgbm import LGBMClassifier

from cv import (
    COMPUTED, N_SPLITS, NUTRIENTS, ROOT, SEED,
    compare, evaluate, format_results, load_dev, load_oof, make_folds, oof_proba, save_oof,
)

REPORT = ROOT / "reports" / "lgbm_ablations_cv.txt"

FEATURE_SETS = {
    "A_raw": NUTRIENTS,
    "A_full": NUTRIENTS + COMPUTED,
    "B1_raw": NUTRIENTS + ["food_group"],
    "B1_full": NUTRIENTS + COMPUTED + ["food_group"],
    "B2_raw": NUTRIENTS + ["food_category"],
    "B2_full": NUTRIENTS + COMPUTED + ["food_category"],
}

# (X, Y, question answered)
COMPARISONS = [
    ("lgbm_B2_full", "category_majority", "Do nutrients add to the hybrid category? (key)"),
    ("lgbm_B1_full", "food_group_majority", "Do nutrients add to the food group?"),
    ("lgbm_A_full", "logistic_regression", "Does LightGBM beat a linear model on nutrients?"),
    ("lgbm_B1_full", "lgbm_A_full", "Does the food group add to nutrients?"),
    ("lgbm_B2_full", "lgbm_A_full", "Does the hybrid category add to nutrients?"),
    ("lgbm_B2_full", "lgbm_B1_full", "Fine vs broad category"),
    ("lgbm_A_full", "lgbm_A_raw", "Do computed features help? (A)"),
    ("lgbm_B2_full", "lgbm_B2_raw", "Do computed features help? (B2)"),
]


def make_model() -> LGBMClassifier:
    """LightGBM with default hyperparameters, balanced class weights, fixed seed."""
    return LGBMClassifier(class_weight="balanced", random_state=SEED, verbose=-1)


def main() -> None:
    print("Loading development set...")
    df = load_dev()
    # LightGBM treats pandas 'category' columns as categorical variables.
    # Categories are fixed on the whole development set so that every fold
    # uses the same coding (no target information is involved).
    for col in ["food_group", "food_category"]:
        df[col] = df[col].astype("category")

    print(f"{len(df):,} products. Building {N_SPLITS} grouped folds (about a minute)...")
    folds = make_folds(df)

    probas, blocks = {}, []
    summary = [f"{'Model':<16}{'features':>9}{'macro F1':>10}{'95% CI':>15}{'accuracy':>10}{'MCC':>7}{'log loss':>10}"]
    for set_name, features in FEATURE_SETS.items():
        name = f"lgbm_{set_name}"
        print(f"Running {name} ({len(features)} features, {N_SPLITS} folds)...")
        proba = oof_proba(make_model(), df, features, folds)
        probas[name] = proba
        save_oof(name, df, proba, folds)
        r = evaluate(df, proba, folds)
        blocks.append(format_results(name, f"Features: {', '.join(features)}", r))
        lo, hi = r["macro_f1_ci"]
        summary.append(
            f"{name:<16}{len(features):>9}{r['macro_f1']:>10.3f}{f'{lo:.3f}-{hi:.3f}':>15}"
            f"{r['accuracy']:>10.3f}{r['mcc']:>7.3f}{r['log_loss']:>10.3f}"
        )

    print("Paired comparisons...")
    comp = [f"{'X':<14}{'Y':<21}{'X - Y':>8}{'95% CI':>18}  verdict / question"]
    for x, y, question in COMPARISONS:
        px = probas[x] if x in probas else load_oof(x, df)
        py = probas[y] if y in probas else load_oof(y, df)
        c = compare(df, px, py)
        lo, hi = c["ci"]
        comp.append(
            f"{x:<14}{y:<21}{c['diff']:>+8.3f}{f'{lo:+.3f} to {hi:+.3f}':>18}  "
            f"{c['verdict']} / {question}"
        )

    header = [
        "LightGBM ablations - grouped cross-validation on the development set",
        "=====================================================================",
        f"Development products: {len(df):,} (test set excluded, never used)",
        "Model: LGBMClassifier, default hyperparameters (not tuned yet), "
        f"class_weight='balanced', random_state={SEED}",
        "Same folds as reports/baselines_cv.txt. Metrics on out-of-fold predictions;",
        "95% CI = bootstrap on groups (1,000 draws). Comparisons: paired bootstrap,",
        "X beats Y if the interval of the difference in macro F1 excludes 0.",
        "",
        *summary,
        "",
        "Paired comparisons (macro F1)",
        *comp,
        "",
    ]
    text = "\n".join(header) + "\n" + "\n".join(blocks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print()
    print("\n".join(header))
    print(f"Per-model details in {REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()