"""List of flagged products for Open Food Facts: French products whose NOVA label
the model strongly disputes.

Every labeled product is scored by a model that never saw it: development
products by their out-of-fold prediction (recalibrated with the cross-fitted
correction of src/calibration.py), test products by the final model
(src/evaluate_test.py). A product is flagged when the recalibrated B2_full gives a
probability of at least 0.9 to a class other than its label, as in section 8 of
the protocol.

Each flag comes with:
- the type of disagreement (same four types as src/sample_confident_errors.py)
  and, if reports/confident_errors_verdicts.csv exists, the share of sheets with
  something to fix found by the manual check for that type;
- hints computed from the sheet: no ingredient list, only one or two ingredients,
  or a near-zero nutrition table (energy below 10 kcal per 100 g, often a blind
  spot of the model: water, coffee, tea).

Output: reports/off_flags_france.csv, most reliable types first.

Usage (from the repository root):
    python src/export_flags.py
"""

import numpy as np
import pandas as pd

from calibration import fitted_correction
from cv import CLASSES, PRED_DIR, ROOT, load_oof, make_folds
from evaluate_test import CONFIDENT, load_labeled
from sample_confident_errors import disagreement_type

OUTPUT = ROOT / "reports" / "off_flags_france.csv"
VERDICTS = ROOT / "reports" / "confident_errors_verdicts.csv"
MODEL = "lgbm_B2_full"
NEAR_ZERO_KCAL = 10
# Most reliable types first (manual check, section 8).
TYPE_ORDER = ["label 1, model 3-4", "involves NOVA 2", "model lower", "label 3, model 4"]
SHEET_ERRORS = {"label_wrong", "nutrients_wrong", "category_wrong"}


def predictions(labeled: pd.DataFrame) -> pd.DataFrame:
    """Recalibrated B2_full probabilities for every labeled product, each from a model that never saw it."""
    dev = labeled[~labeled["is_test"]].reset_index(drop=True)
    y = dev["nova_group"].to_numpy()
    raw = load_oof(MODEL, dev)
    dev_proba = fitted_correction(raw, y, make_folds(dev))
    dev_pred = pd.DataFrame(dev_proba, columns=[f"p{c}" for c in CLASSES])
    dev_pred.insert(0, "code", dev["code"].to_numpy())

    test_pred = pd.read_parquet(PRED_DIR / f"test_{MODEL}_recal.parquet")
    test_pred = test_pred[["code"] + [f"p{c}" for c in CLASSES]]
    proba = pd.concat([dev_pred, test_pred], ignore_index=True)
    if proba["code"].duplicated().any() or len(proba) != len(labeled):
        raise ValueError("Predictions do not cover each labeled product exactly once.")
    return proba


def type_precision() -> dict:
    """Share of sheets with something to fix, by type of disagreement, from the manual check."""
    if not VERDICTS.exists():
        return {}
    v = pd.read_csv(VERDICTS, dtype={"code": str})
    return v.assign(error=v["verdict"].isin(SHEET_ERRORS)).groupby("type")["error"].mean().to_dict()


def reason(row: pd.Series) -> str:
    text = (f"Label NOVA {row.current_nova}, model predicts NOVA {row.predicted_nova} "
            f"({row.probability:.0%}).")
    if row.no_ingredient_list:
        text += " No ingredient list."
    elif row.few_ingredients:
        text += f" Only {int(row.ingredients_n)} ingredient(s) listed."
    if row.near_zero_nutrients:
        text += " Near-zero nutrition table: often a model blind spot."
    return text


def main() -> None:
    print("Loading labeled products...")
    labeled = load_labeled()
    print(f"{len(labeled):,} labeled products. Scoring them (about a minute)...")
    proba = predictions(labeled)
    df = labeled.merge(proba, on="code", validate="one_to_one")

    p = df[[f"p{c}" for c in CLASSES]].to_numpy()
    df["predicted_nova"] = CLASSES[p.argmax(axis=1)]
    df["probability"] = p.max(axis=1).round(3)
    df["current_nova"] = df["nova_group"]
    flags = df[(df["probability"] >= CONFIDENT) & (df["predicted_nova"] != df["current_nova"])].copy()

    flags["disagreement_type"] = [disagreement_type(l, q) for l, q in zip(flags["current_nova"], flags["predicted_nova"])]
    precision = type_precision()
    if precision:
        flags["type_precision"] = flags["disagreement_type"].map(precision).round(2)
    flags["no_ingredient_list"] = flags["ingredients_n"].isna() | (flags["ingredients_n"] == 0)
    flags["few_ingredients"] = ~flags["no_ingredient_list"] & (flags["ingredients_n"] <= 2)
    flags["near_zero_nutrients"] = flags["energy_kcal"] < NEAR_ZERO_KCAL
    flags["reason"] = flags.apply(reason, axis=1)
    flags["product"] = flags["group_id"]
    flags["url"] = "https://world.openfoodfacts.org/product/" + flags["code"]

    flags["disagreement_type"] = pd.Categorical(flags["disagreement_type"], categories=TYPE_ORDER, ordered=True)
    flags = flags.sort_values(["disagreement_type", "probability"], ascending=[True, False])
    columns = ["code", "product", "current_nova", "predicted_nova", "probability", "disagreement_type",
               *(["type_precision"] if precision else []), "reason",
               "no_ingredient_list", "few_ingredients", "near_zero_nutrients", "url"]
    flags[columns].to_csv(OUTPUT, index=False)

    print(f"\n{len(flags):,} flagged products out of {len(df):,} ({len(flags) / len(df):.1%}):")
    for t in TYPE_ORDER:
        sub = flags[flags["disagreement_type"] == t]
        share = f", manual check: {precision[t]:.0%} with something to fix" if t in precision else ""
        print(f"  {t:<20}{len(sub):>7,}{share}")
    print(f"Hints: no ingredient list {flags['no_ingredient_list'].sum():,}, "
          f"one or two ingredients {flags['few_ingredients'].sum():,}, "
          f"near-zero nutrition table {flags['near_zero_nutrients'].sum():,}")
    print(f"Written: {OUTPUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()