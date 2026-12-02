"""Random vs grouped cross-validation (section 5 of the evaluation protocol).

Same model, same hyperparameters, same development set: only the way the
development set is cut into 5 folds changes.
- grouped (reference, used everywhere else): all variants of a product (same
  group_id) are in the same fold, so a product is never predicted by a model
  that was trained on one of its variants;
- random: products are assigned to folds at random (stratified by NOVA, like
  the grouped folds), so variants of the same product can end up on both sides.

The difference in macro F1 measures the leakage between variants: what a random
split adds to the score because the model was trained on another barcode of the
same product. Most published work uses random splits (e.g. Arora et al.).

Models: lgbm_B2_full (the model declared in section 5) and lgbm_A_full
(nutrients only, the closest to published nutrient-only models; added in a
dated entry of the protocol's "Changes" section).

Runs on the development set only; the test set is never used.
Requires the grouped predictions: run src/lgbm_ablations.py first.

Outputs: reports/random_split_cv.txt and data/predictions/oof_lgbm_<set>_random.parquet.

Usage (from the repository root):
    python src/random_split_cv.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from cv import (
    N_SPLITS, ROOT, SEED,
    compare, evaluate, format_results, load_dev, load_oof, make_folds, oof_proba,
    save_oof, segment_macro_f1, twin_in_other_fold,
)
from lgbm_ablations import FEATURE_SETS, load_params, make_model

REPORT = ROOT / "reports" / "random_split_cv.txt"
MODELS = ["B2_full", "A_full"]


def make_random_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold number (0 to 4) of each row: stratified by NOVA, groups ignored."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = np.full(len(df), -1)
    for k, (_, val_idx) in enumerate(skf.split(df, df["nova_group"])):
        folds[val_idx] = k
    return folds


def variant_in_other_fold(df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    """True if another product of the same group (a variant) is in another fold.

    Such a variant was in the training data when this product was predicted.
    """
    g = pd.Series(df["group_id"].to_numpy())
    n_group = g.map(g.value_counts())
    n_same_fold = pd.DataFrame({"g": g, "f": folds}).groupby(["g", "f"])["g"].transform("size")
    return (n_group - n_same_fold > 0).to_numpy()


def pct(mask: np.ndarray) -> str:
    return f"{mask.sum():,} ({100 * mask.mean():.1f}%)"


def main() -> None:
    params = load_params()
    print(f"Hyperparameters: {params}")
    print("Loading development set...")
    df = load_dev()
    if df["group_id"].isna().any():
        raise ValueError("Some products have no group_id.")
    # Same categorical coding as src/lgbm_ablations.py.
    for col in ["food_group", "food_category"]:
        df[col] = df[col].astype("category")

    print(f"{len(df):,} products. Building grouped and random folds (about a minute)...")
    grouped = make_folds(df)
    random_ = make_random_folds(df)

    # Sanity check: the grouped folds never split a group.
    if variant_in_other_fold(df, grouped).any():
        raise ValueError("The grouped folds split a group: they should not.")
    variant = variant_in_other_fold(df, random_)
    twin_g, twin_r = twin_in_other_fold(df, grouped), twin_in_other_fold(df, random_)

    summary = [f"{'Model':<15}{'split':<9}{'macro F1':>9}{'95% CI':>15}{'accuracy':>10}{'MCC':>7}{'log loss':>10}"]
    comp = [f"{'Model':<15}{'random - grouped':>17}{'95% CI':>20}  verdict"]
    segments = [f"{'Model':<15}{'segment (random split)':<32}{'products':>10}{'grouped':>9}{'random':>8}{'gap':>8}"]
    blocks = []

    for set_name in MODELS:
        name = f"lgbm_{set_name}"
        features = FEATURE_SETS[set_name]
        print(f"Running {name} with random folds ({len(features)} features, {N_SPLITS} folds)...")
        p_grouped = load_oof(name, df)
        p_random = oof_proba(make_model(params), df, features, random_)
        save_oof(f"{name}_random", df, p_random, random_)

        for split, p, folds in [("grouped", p_grouped, grouped), ("random", p_random, random_)]:
            r = evaluate(df, p, folds)
            lo, hi = r["macro_f1_ci"]
            summary.append(
                f"{name:<15}{split:<9}{r['macro_f1']:>9.3f}{f'{lo:.3f}-{hi:.3f}':>15}"
                f"{r['accuracy']:>10.3f}{r['mcc']:>7.3f}{r['log_loss']:>10.3f}"
            )
            if split == "random":
                blocks.append(format_results(
                    f"{name} - RANDOM folds", f"Features: {', '.join(features)}", r
                ))

        c = compare(df, p_random, p_grouped)
        lo, hi = c["ci"]
        verdict = {"X better": "random higher", "Y better": "grouped higher"}.get(c["verdict"], c["verdict"])
        comp.append(f"{name:<15}{c['diff']:>+17.3f}{f'{lo:+.3f} to {hi:+.3f}':>20}  {verdict}")

        for label, mask in [("variant in training", variant), ("no variant in training", ~variant)]:
            f_g, f_r = segment_macro_f1(df, p_grouped, mask), segment_macro_f1(df, p_random, mask)
            segments.append(f"{name:<15}{label:<32}{mask.sum():>10,}{f_g:>9.3f}{f_r:>8.3f}{f_r - f_g:>+8.3f}")

    header = [
        "Random vs grouped cross-validation on the development set",
        "=========================================================",
        f"Development products: {len(df):,} (test set excluded, never used)",
        f"Model: LGBMClassifier, tuned hyperparameters {params},",
        f"class_weight='balanced', random_state={SEED}",
        "Grouped folds: StratifiedGroupKFold on group_id (same folds as the other reports).",
        "Random folds: StratifiedKFold, stratified by NOVA, groups ignored, same seed.",
        "Only the folds change: same products, features, hyperparameters and metrics.",
        "95% CI = bootstrap on groups (1,000 draws); comparison = paired bootstrap.",
        "",
        "Products with a variant (same group_id) in another fold, i.e. seen in training:",
        f"  grouped folds: 0 (0.0%)   random folds: {pct(variant)}",
        "Products with a nutrient twin (same 8 nutrients, 2 decimals) in another fold:",
        f"  grouped folds: {pct(twin_g)}   random folds: {pct(twin_r)}",
        "",
        *summary,
        "",
        "Paired comparison (macro F1, same products)",
        *comp,
        "",
        "Where does the difference come from? Macro F1 by segment of the random split",
        "(grouped = the same products, predicted with the grouped folds)",
        *segments,
        "",
        "Per-class details below are for the random folds; for the grouped folds,",
        "see reports/lgbm_ablations_cv.txt.",
        "",
    ]
    text = "\n".join(header) + "\n" + "\n".join(blocks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print()
    print("\n".join(header))
    print(f"Per-class details in {REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()