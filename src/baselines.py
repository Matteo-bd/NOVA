"""Baselines of the evaluation protocol (section 4), in grouped cross-validation.

Runs on the development set only (80%); the test set is never used.
1. always_nova4: predicts the majority class (NOVA 4) for every product.
2. food_group_majority: predicts the most frequent NOVA of the product's food
   group (12 values), learned on the training folds only. Same category
   information as ablation B1.
3. category_majority: same with the hybrid food category (43 values). Same
   category information as ablation B2: this is the key comparison.
4. logistic_regression: multinomial logistic regression on nutrients and
   computed features (median imputation + standardization, in a Pipeline).

Outputs: reports/baselines_cv.txt and data/predictions/oof_<model>.parquet.

Usage (from the repository root):
    python src/baselines.py
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv import (
    COMPUTED, N_SPLITS, NUTRIENTS, ROOT, SEED,
    evaluate, format_results, load_dev, make_folds, oof_proba, save_oof,
)

REPORT = ROOT / "reports" / "baselines_cv.txt"


class CategoryMajority(ClassifierMixin, BaseEstimator):
    """Predicts the most frequent NOVA of each category seen in training.

    Probabilities are the NOVA shares within the category, with add-one
    smoothing so that no class gets probability 0 (log loss would be infinite).
    Categories never seen in training get the overall NOVA shares.
    """

    def __init__(self, column="food_category", alpha=1.0):
        self.column = column
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        counts = pd.crosstab(X[self.column].to_numpy(), y)
        counts = counts.reindex(columns=self.classes_, fill_value=0) + self.alpha
        self.table_ = counts.div(counts.sum(axis=1), axis=0)
        prior = pd.Series(y).value_counts(normalize=True)
        self.prior_ = prior.reindex(self.classes_, fill_value=0).to_numpy()
        return self

    def predict_proba(self, X):
        # np.array(...) makes a writable copy (pandas may return read-only views).
        p = np.array(self.table_.reindex(X[self.column].to_numpy()), dtype=float)
        unseen = np.isnan(p).any(axis=1)
        p[unseen] = self.prior_
        return p

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


MODELS = {
    "always_nova4": (
        # "prior" predicts the majority class (NOVA 4) and returns the class
        # shares as probabilities, so log loss stays finite.
        DummyClassifier(strategy="prior"),
        ["energy_kcal"],  # ignored by the model, any column works
        "Predicts NOVA 4 for every product (probabilities = class shares).",
    ),
    "food_group_majority": (
        CategoryMajority(column="food_group"),
        ["food_group"],
        "Most frequent NOVA of the food group (12 values), learned on training folds. "
        "Reference for ablation B1.",
    ),
    "category_majority": (
        CategoryMajority(column="food_category"),
        ["food_category"],
        "Most frequent NOVA of the food category (43 values), learned on training folds. "
        "Reference for ablation B2 (key comparison).",
    ),
    "logistic_regression": (
        Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]),
        NUTRIENTS + COMPUTED,
        "Multinomial logistic regression, nutrients + computed features, "
        "median imputation, standardized, class_weight='balanced'.",
    ),
}


def main() -> None:
    print("Loading development set...")
    df = load_dev()
    print(f"{len(df):,} products. Building {N_SPLITS} grouped folds (about a minute)...")
    folds = make_folds(df)

    blocks = []
    summary = [f"{'Model':<22}{'macro F1':>9}{'95% CI':>15}{'accuracy':>10}{'MCC':>7}{'log loss':>10}"]
    for name, (model, features, description) in MODELS.items():
        print(f"Running {name}...")
        proba = oof_proba(model, df, features, folds)
        r = evaluate(df, proba, folds)
        save_oof(name, df, proba, folds)
        blocks.append(format_results(name, description, r))
        lo, hi = r["macro_f1_ci"]
        summary.append(
            f"{name:<22}{r['macro_f1']:>9.3f}{f'{lo:.3f}-{hi:.3f}':>15}"
            f"{r['accuracy']:>10.3f}{r['mcc']:>7.3f}{r['log_loss']:>10.3f}"
        )

    fold_sizes = ", ".join(f"{(folds == k).sum():,}" for k in range(N_SPLITS))
    header = [
        "Baselines - grouped cross-validation on the development set",
        "============================================================",
        f"Development products: {len(df):,} (test set excluded, never used)",
        f"Folds: StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
        f"random_state={SEED}) on group_id; sizes: {fold_sizes}",
        "Metrics on out-of-fold predictions; 95% CI = bootstrap on groups (1,000 draws).",
        "",
        *summary,
        "",
    ]
    text = "\n".join(header) + "\n" + "\n".join(blocks)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"Written: {REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()