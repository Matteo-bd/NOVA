"""Stratified sample of the confident test errors, for the manual check of
section 8 of the evaluation protocol.

Confident errors (reports/test_confident_errors.csv) are test products for which
the recalibrated B2_full gives a probability of at least 0.9 to a class other
than the label. They are split into four types of disagreement, which call for
different checks:
- "label 1, model 3-4": the model sees a processed product where the label says
  unprocessed (missing ingredients?);
- "label 3, model 4": the fuzzy boundary between processed and ultra-processed;
- "model lower": the model predicts a lower group than the label, NOVA 2 aside
  (additives or sweeteners invisible in the nutrients?);
- "involves NOVA 2": the label or the prediction is NOVA 2 (wrong category?).
Up to 20 products are drawn from each type, at random with a fixed seed, with at
most one product per group (variants of the same product would repeat a check).

Output: reports/confident_errors_sample.csv, one row per sampled product, with a
link to its Open Food Facts page and the size of its type, used to weight the
results.

Usage (from the repository root):
    python src/sample_confident_errors.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ERRORS = ROOT / "reports" / "test_confident_errors.csv"
SAMPLE = ROOT / "reports" / "confident_errors_sample.csv"
PER_TYPE = 20
SEED = 42
TYPES = ["label 1, model 3-4", "label 3, model 4", "model lower", "involves NOVA 2"]


def disagreement_type(label: int, predicted: int) -> str:
    if label == 2 or predicted == 2:
        return "involves NOVA 2"
    if predicted < label:
        return "model lower"
    if label == 1:
        return "label 1, model 3-4"
    return "label 3, model 4"


def main() -> None:
    errors = pd.read_csv(ERRORS, dtype={"code": str})
    errors["type"] = [disagreement_type(l, p) for l, p in zip(errors["nova_group"], errors["predicted"])]
    sizes = errors["type"].value_counts()

    # One product per group, then up to PER_TYPE products per type.
    one_per_group = errors.sample(frac=1, random_state=SEED).drop_duplicates("group_id")
    sample = one_per_group.groupby("type").head(PER_TYPE).copy()
    sample["type_size"] = sample["type"].map(sizes)
    sample["url"] = "https://world.openfoodfacts.org/product/" + sample["code"]
    sample["type"] = pd.Categorical(sample["type"], categories=TYPES, ordered=True)
    sample = sample.sort_values(["type", "probability"], ascending=[True, False])

    columns = ["type", "type_size", "code", "group_id", "nova_group", "predicted", "probability",
               "food_category", "ingredients_n", "url"]
    sample[columns].to_csv(SAMPLE, index=False)

    print(f"{len(errors):,} confident errors, by type of disagreement:")
    for t in TYPES:
        print(f"  {t:<20}{sizes.get(t, 0):>6,}  sampled: {(sample['type'] == t).sum()}")
    print(f"Written: {SAMPLE.relative_to(ROOT).as_posix()} ({len(sample)} products)")


if __name__ == "__main__":
    main()