"""Shared tools for grouped cross-validation on the development set.

Implements sections 2 and 3 of docs/evaluation_protocol.md, so that every model
(baselines, LightGBM, ablations) is evaluated in exactly the same way:
- development set = labelled products minus the test set (data/splits/test_codes.csv);
- 5 grouped and stratified folds on group_id (same seed as the test split);
- out-of-fold predictions: each development product is predicted once, by a
  model that never saw its group;
- metrics: macro F1 (main), accuracy, MCC, per-class F1 and recall, confusion
  matrix, log loss, Brier score, and a 95% bootstrap interval on groups;
- paired comparison of two models (decision rule of section 3).

The test set is never loaded here.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"
TEST_CODES = ROOT / "data" / "splits" / "test_codes.csv"
PRED_DIR = ROOT / "data" / "predictions"

CLASSES = np.array([1, 2, 3, 4])
N_SPLITS = 5
SEED = 42
N_BOOT = 1000

# Feature sets (section 4 of the protocol).
NUTRIENTS = [
    "energy_kcal", "fat", "saturated_fat", "carbohydrates",
    "sugars", "fiber", "proteins", "salt", "fiber_missing",
]
COMPUTED = [
    "sugars_to_carbs", "satfat_to_fat", "energy_from_fat", "energy_from_carbs",
    "energy_from_proteins", "energy_gap", "no_salt",
]
CATEGORIES = ["food_group", "food_category"]

# Guard-rail (section 7): these columns are derived from ingredients and must
# never be used as model inputs.
FORBIDDEN = {"ingredients_n", "additives_n"}


def load_dev() -> pd.DataFrame:
    """Labelled products that are NOT in the test set, sorted by barcode."""
    feats, test = FEATURES.as_posix(), TEST_CODES.as_posix()
    columns = [*NUTRIENTS, *COMPUTED, *CATEGORIES]
    if FORBIDDEN & set(columns):
        raise ValueError(f"Forbidden columns used as features: {FORBIDDEN & set(columns)}")

    numeric = ", ".join(f"CAST({c} AS DOUBLE) AS {c}" for c in NUTRIENTS + COMPUTED)
    categorical = ", ".join(f"COALESCE({c}, 'unknown') AS {c}" for c in CATEGORIES)
    con = duckdb.connect()
    test_codes = f"SELECT code FROM read_csv('{test}', header=true, all_varchar=true)"
    df = con.execute(
        f"""
        SELECT CAST(code AS VARCHAR) AS code, group_id,
               CAST(nova_group AS INTEGER) AS nova_group,
               {numeric}, {categorical}
        FROM read_parquet('{feats}')
        WHERE nova_group IS NOT NULL
          AND CAST(code AS VARCHAR) NOT IN ({test_codes})
        ORDER BY code
        """
    ).df()
    n_labelled = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{feats}') WHERE nova_group IS NOT NULL"
    ).fetchone()[0]
    n_test = con.execute(f"SELECT COUNT(*) FROM ({test_codes})").fetchone()[0]
    con.close()

    if len(df) + n_test != n_labelled:
        raise ValueError(
            f"dev ({len(df):,}) + test ({n_test:,}) != labelled ({n_labelled:,}): "
            "the test codes do not match features.parquet."
        )
    return df


def make_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold number (0 to 4) of each row: grouped by group_id, stratified by NOVA."""
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = np.full(len(df), -1)
    for k, (_, val_idx) in enumerate(sgkf.split(df, df["nova_group"], df["group_id"])):
        folds[val_idx] = k
    return folds


def oof_proba(model, df: pd.DataFrame, features: list[str], folds: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities (one column per NOVA class, in CLASSES order).

    For each fold, a fresh copy of the model is trained on the other 4 folds,
    so any preprocessing inside a Pipeline is learned on training folds only.
    """
    if FORBIDDEN & set(features):
        raise ValueError(f"Forbidden columns used as features: {FORBIDDEN & set(features)}")
    y = df["nova_group"].to_numpy()
    proba = np.zeros((len(df), len(CLASSES)))
    for k in range(N_SPLITS):
        train, val = folds != k, folds == k
        fitted = clone(model).fit(df.loc[train, features], y[train])
        p = fitted.predict_proba(df.loc[val, features])
        # Put the columns in CLASSES order, whatever order the model uses.
        cols = [list(fitted.classes_).index(c) for c in CLASSES]
        proba[val] = p[:, cols]
    return proba


def macro_f1_from_confusion(conf: np.ndarray) -> float:
    """Macro F1 from a confusion matrix (rows = true, columns = predicted).

    F1 of a class = 2 TP / (2 TP + FP + FN) = 2 TP / (row total + column total),
    taken as 0 when the class is never true nor predicted.
    """
    tp = np.diag(conf)
    denom = conf.sum(axis=1) + conf.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom > 0)
    return float(f1.mean())


def _per_group_confusion(y, pred, g, n_groups) -> np.ndarray:
    """One small confusion matrix per group, flattened to k*k cells."""
    k = len(CLASSES)
    cell = np.searchsorted(CLASSES, y) * k + np.searchsorted(CLASSES, pred)
    per_group = np.zeros((n_groups, k * k))
    np.add.at(per_group, (g, cell), 1)
    return per_group


def bootstrap_macro_f1(y, pred, groups, n_boot=N_BOOT, seed=SEED, pred_other=None) -> np.ndarray:
    """Macro F1 on n_boot resamples of groups (with replacement).

    Groups, not products, are resampled: variants of the same product are not
    independent, so resampling products would give intervals that are too narrow.

    If pred_other is given, returns the paired difference
    macro F1(pred) - macro F1(pred_other), computed on the SAME resamples
    (paired bootstrap, section 3 of the protocol).
    """
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    n_groups, k = g.max() + 1, len(CLASSES)
    conf_x = _per_group_confusion(y, pred, g, n_groups)
    conf_y = None if pred_other is None else _per_group_confusion(y, pred_other, g, n_groups)

    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        weights = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        scores[b] = macro_f1_from_confusion((weights @ conf_x).reshape(k, k))
        if conf_y is not None:
            scores[b] -= macro_f1_from_confusion((weights @ conf_y).reshape(k, k))
    return scores


def compare(df: pd.DataFrame, proba_x: np.ndarray, proba_y: np.ndarray) -> dict:
    """Paired comparison of two models on the same products (decision rule, section 3).

    X beats Y if the 95% interval of the difference in macro F1 excludes 0.
    """
    y = df["nova_group"].to_numpy()
    pred_x, pred_y = CLASSES[proba_x.argmax(axis=1)], CLASSES[proba_y.argmax(axis=1)]
    diffs = bootstrap_macro_f1(y, pred_x, df["group_id"].to_numpy(), pred_other=pred_y)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    diff = (
        macro_f1_from_confusion(confusion_matrix(y, pred_x, labels=CLASSES))
        - macro_f1_from_confusion(confusion_matrix(y, pred_y, labels=CLASSES))
    )
    verdict = "X better" if lo > 0 else "Y better" if hi < 0 else "no significant difference"
    return {"diff": diff, "ci": (float(lo), float(hi)), "verdict": verdict}


def evaluate(df: pd.DataFrame, proba: np.ndarray, folds: np.ndarray) -> dict:
    """All metrics of the protocol, computed on out-of-fold predictions."""
    y = df["nova_group"].to_numpy()
    pred = CLASSES[proba.argmax(axis=1)]
    conf = confusion_matrix(y, pred, labels=CLASSES)

    per_fold = [
        macro_f1_from_confusion(confusion_matrix(y[folds == k], pred[folds == k], labels=CLASSES))
        for k in range(N_SPLITS)
    ]
    boot = bootstrap_macro_f1(y, pred, df["group_id"].to_numpy())
    _, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=CLASSES, zero_division=0
    )
    onehot = (y[:, None] == CLASSES[None, :]).astype(float)

    return {
        "macro_f1": macro_f1_from_confusion(conf),
        "macro_f1_ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        "macro_f1_folds": per_fold,
        "accuracy": accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "log_loss": log_loss(y, proba, labels=CLASSES),
        "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion": conf,
    }


def save_oof(name: str, df: pd.DataFrame, proba: np.ndarray, folds: np.ndarray) -> Path:
    """Save out-of-fold probabilities, for paired comparisons between models later."""
    out = df[["code", "group_id", "nova_group"]].copy()
    out["fold"] = folds
    for j, c in enumerate(CLASSES):
        out[f"p{c}"] = proba[:, j]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"oof_{name}.parquet"
    out.to_parquet(path, index=False)
    return path


TWIN_COLUMNS = [c for c in NUTRIENTS if c != "fiber_missing"]  # the 8 nutrients


def twin_in_other_fold(df: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
    """True if another product with exactly the same nutrition table is in another fold.

    Such a product was in the training data when this one was predicted, so the
    model could recognize the table instead of generalizing (see
    src/check_twins.py and reports/nutrient_twins.txt). Same definition as there:
    the 8 nutrients rounded to 2 decimals, missing fiber counting as a value.
    """
    table = pd.Series(pd.util.hash_pandas_object(df[TWIN_COLUMNS].round(2), index=False).to_numpy())
    n_table = table.map(table.value_counts())
    n_same_fold = pd.DataFrame({"t": table, "f": folds}).groupby(["t", "f"])["t"].transform("size")
    return (n_table - n_same_fold > 0).to_numpy()


def segment_macro_f1(df: pd.DataFrame, proba: np.ndarray, mask: np.ndarray) -> float:
    """Macro F1 on a subset of products (a filter on predictions, nothing is retrained)."""
    y = df["nova_group"].to_numpy()[mask]
    pred = CLASSES[proba[mask].argmax(axis=1)]
    return macro_f1_from_confusion(confusion_matrix(y, pred, labels=CLASSES))


def load_oof(name: str, df: pd.DataFrame) -> np.ndarray:
    """Read saved out-of-fold probabilities, aligned on the rows of df (by barcode)."""
    path = PRED_DIR / f"oof_{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} not found: run the script that creates it first.")
    oof = pd.read_parquet(path)
    aligned = df[["code"]].merge(oof, on="code", how="left", validate="one_to_one")
    cols = [f"p{c}" for c in CLASSES]
    if aligned[cols].isna().any().any():
        raise ValueError(f"oof_{name} does not cover all development products.")
    return aligned[cols].to_numpy()


def format_results(name: str, description: str, r: dict) -> str:
    """Readable block of text for one model."""
    lo, hi = r["macro_f1_ci"]
    folds = ", ".join(f"{s:.3f}" for s in r["macro_f1_folds"])
    lines = [
        f"--- {name} ---",
        description,
        f"Macro F1:  {r['macro_f1']:.3f}  (95% CI {lo:.3f}-{hi:.3f}; folds: {folds})",
        f"Accuracy:  {r['accuracy']:.3f}",
        f"MCC:       {r['mcc']:.3f}",
        f"Log loss:  {r['log_loss']:.3f}",
        f"Brier:     {r['brier']:.3f}",
        "",
        f"{'NOVA':<6}{'support':>10}{'recall':>9}{'F1':>8}",
    ]
    for c, s, rec, f in zip(CLASSES, r["support"], r["recall"], r["f1"]):
        lines.append(f"{c:<6}{s:>10,}{rec:>9.3f}{f:>8.3f}")
    lines += ["", "Confusion matrix (rows = true NOVA, columns = predicted NOVA)"]
    lines.append(" " * 6 + "".join(f"{c:>9}" for c in CLASSES))
    for c, row in zip(CLASSES, r["confusion"]):
        lines.append(f"{c:<6}" + "".join(f"{v:>9,}" for v in row))
    return "\n".join(lines) + "\n"