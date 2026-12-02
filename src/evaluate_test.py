"""Final evaluation on the test set (sections 4, 6 and 8 of the evaluation protocol).

Every model declared in the protocol is trained once on the whole development
set (80%), then predicts the test set (20%) once:
- the 4 baselines of src/baselines.py;
- the 6 LightGBM feature sets of src/lgbm_ablations.py, with the tuned
  hyperparameters, each reported raw and recalibrated (entry 2026-12-02: a
  logistic regression on the 4 log-probabilities, fitted on the development
  out-of-fold predictions of the same model).

Reported: the metrics of section 3 (macro F1 with a 95% bootstrap interval over
groups, accuracy, MCC, per-class recall and F1, confusion matrix, log loss,
Brier score, calibration error), the paired comparisons of the ablations, and
the segments of section 6:
- products with and without a nutrient twin (their nutrition table appears in
  the development set);
- products without a food group ("unknown");
- NOVA 2 circularity check: NOVA 2 recall and F1 of A vs B1/B2, on all test
  products and on those with at least one recognized ingredient;
- each hybrid category with at least 200 test products.
In segments, macro F1 is averaged over the classes present in the segment
(a class absent from a segment has no F1), and accuracy is shown next to it.
Confident errors (probability >= 0.9 for a class other than the label, from the
recalibrated B2_full) are exported for the manual check of section 8.

The number of recognized ingredients is read only to define the circularity
segment; it is never a model input.

Two modes:
    python src/evaluate_test.py --dry-run
        Rehearsal on the development set only: trains on development folds 1-4
        and evaluates on fold 0, with exactly the same code. Test rows are dropped
        right after loading and never used. Outputs go to data/dry_run/ (not
        versioned). Run it as often as needed. Its recalibration is slightly
        optimistic (the out-of-fold predictions it is fitted on come from models
        that saw fold 0): it checks the code; its scores are not results.
    python src/evaluate_test.py --final
        The real, one-time evaluation. Refuses to run if the test report already
        exists, if the repository has uncommitted changes, or if the current
        commit has not been pushed; the commit hash is recorded in the report.
        Outputs: reports/test_results.txt, reports/test_confident_errors.csv,
        data/predictions/test_<model>.parquet.
"""

import argparse
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, matthews_corrcoef

from baselines import MODELS as BASELINES
from calibration import summarize as calibration_summary
from cv import (
    CATEGORIES, CLASSES, COMPUTED, FEATURES, FORBIDDEN, NUTRIENTS, PRED_DIR, ROOT, SEED,
    TEST_CODES, TWIN_COLUMNS, bootstrap_macro_f1, compare, load_oof, macro_f1_from_confusion,
    make_folds,
)
from lgbm_ablations import COMPARISONS, FEATURE_SETS, load_params, make_model

FINAL_REPORT = ROOT / "reports" / "test_results.txt"
FINAL_ERRORS = ROOT / "reports" / "test_confident_errors.csv"
DRY_DIR = ROOT / "data" / "dry_run"

MIN_CATEGORY = 200  # categories with fewer test products are not reported separately
CONFIDENT = 0.9  # section 8: confident errors
SEGMENT_MODELS = ["category_majority", "lgbm_A_full", "lgbm_B1_full", "lgbm_B2_full", "lgbm_B2_full_recal"]
CIRCULARITY_MODELS = [f"lgbm_{s}" for s in FEATURE_SETS]
EXTRA_COMPARISONS = [
    ("lgbm_B2_full_recal", "lgbm_B2_full", "Recalibration (B2_full)"),
    ("lgbm_A_full_recal", "lgbm_A_full", "Recalibration (A_full)"),
]


# ---------------------------------------------------------------- safeguards

def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def check_final_allowed() -> str:
    """Stop unless the test set has never been evaluated and the code is committed and pushed."""
    if FINAL_REPORT.exists():
        sys.exit(f"{FINAL_REPORT.relative_to(ROOT).as_posix()} already exists: "
                 "the test set is evaluated only once (protocol, section 2).")
    if git("status", "--porcelain"):
        sys.exit("Uncommitted changes in the repository: commit and push them first, "
                 "so that the evaluated code is exactly the code on GitHub.")
    git("fetch", "--quiet")
    if git("rev-list", "--count", "@{u}..HEAD") != "0":
        sys.exit("The current commit has not been pushed: run git push first.")
    return git("rev-parse", "HEAD")


# ---------------------------------------------------------------- data

def load_labeled() -> pd.DataFrame:
    """All labeled products with an is_test flag and the number of recognized ingredients."""
    import duckdb

    feats, test = FEATURES.as_posix(), TEST_CODES.as_posix()
    numeric = ", ".join(f"CAST({c} AS DOUBLE) AS {c}" for c in NUTRIENTS + COMPUTED)
    categorical = ", ".join(f"COALESCE({c}, 'unknown') AS {c}" for c in CATEGORIES)
    test_codes = f"SELECT code FROM read_csv('{test}', header=true, all_varchar=true)"
    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT CAST(code AS VARCHAR) AS code, group_id,
               CAST(nova_group AS INTEGER) AS nova_group,
               {numeric}, {categorical},
               CAST(ingredients_n AS DOUBLE) AS ingredients_n,
               CAST(code AS VARCHAR) IN ({test_codes}) AS is_test
        FROM read_parquet('{feats}')
        WHERE nova_group IS NOT NULL
        ORDER BY code
        """
    ).df()
    n_test = con.execute(f"SELECT COUNT(*) FROM ({test_codes})").fetchone()[0]
    con.close()
    if df["is_test"].sum() != n_test:
        raise ValueError(f"{df['is_test'].sum():,} labeled products match the {n_test:,} test codes.")
    return df


def split_data(dry_run: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training data, evaluation data): dev vs test, or dev folds 1-4 vs dev fold 0."""
    df = load_labeled()
    dev = df[~df["is_test"]].reset_index(drop=True)
    if dry_run:
        del df  # the test rows are dropped before anything else
        folds = make_folds(dev)
        train, evaluation = dev[folds != 0], dev[folds == 0]
    else:
        train, evaluation = dev, df[df["is_test"]]
    train, evaluation = train.reset_index(drop=True).copy(), evaluation.reset_index(drop=True).copy()
    # Original labels, for segments and exports (the coding below turns a category
    # never seen in training into a missing value).
    for col in CATEGORIES:
        evaluation[f"{col}_label"] = evaluation[col].astype(str)
    # Same categorical coding for both sides, fixed on the training data.
    for col in CATEGORIES:
        train[col] = train[col].astype("category")
        evaluation[col] = pd.Categorical(evaluation[col], categories=train[col].cat.categories)
    return train, evaluation


def table_hash(df: pd.DataFrame) -> pd.Series:
    """Same definition of a nutrition table as cv.twin_in_other_fold (8 nutrients, 2 decimals)."""
    return pd.Series(pd.util.hash_pandas_object(df[TWIN_COLUMNS].round(2), index=False).to_numpy())


# ---------------------------------------------------------------- models

def fit_predict(model, train: pd.DataFrame, evaluation: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Train on the whole training data, return probabilities on the evaluation data (CLASSES order)."""
    if FORBIDDEN & set(features) or "ingredients_n" in features:
        raise ValueError(f"Forbidden columns used as features: {set(features) & (FORBIDDEN | {'ingredients_n'})}")
    fitted = clone(model).fit(train[features], train["nova_group"].to_numpy())
    p = fitted.predict_proba(evaluation[features])
    cols = [list(fitted.classes_).index(c) for c in CLASSES]
    return p[:, cols]


def log_features(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(proba, 1e-6, 1.0))


def recalibrate(name: str, train: pd.DataFrame, proba: np.ndarray) -> np.ndarray:
    """Recalibration of entry 2026-12-02, fitted on the out-of-fold predictions of the training data."""
    oof = load_oof(name, train)
    corrector = LogisticRegression(max_iter=1000).fit(log_features(oof), train["nova_group"].to_numpy())
    cols = [list(corrector.classes_).index(c) for c in CLASSES]
    return corrector.predict_proba(log_features(proba))[:, cols]


# ---------------------------------------------------------------- metrics

def metrics(df: pd.DataFrame, proba: np.ndarray) -> dict:
    y = df["nova_group"].to_numpy()
    pred = CLASSES[proba.argmax(axis=1)]
    conf = confusion_matrix(y, pred, labels=CLASSES)
    boot = bootstrap_macro_f1(y, pred, df["group_id"].to_numpy())
    support = conf.sum(axis=1)
    tp = np.diag(conf)
    cal = calibration_summary(y, proba)
    return {
        "macro_f1": macro_f1_from_confusion(conf),
        "ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        "accuracy": accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "log_loss": log_loss(y, proba, labels=CLASSES),
        "brier": cal["brier"],
        "ece_top": cal["ece_top"],
        "ece_mid": cal["ece_mid"],
        "support": support,
        "recall": np.divide(tp, support, out=np.zeros(len(tp)), where=support > 0),
        "f1": np.divide(2 * tp, support + conf.sum(axis=0), out=np.zeros(len(tp)),
                        where=support + conf.sum(axis=0) > 0),
        "confusion": conf,
    }


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Confusion matrix, also defined for an empty segment (all zeros)."""
    k = len(CLASSES)
    if len(y) == 0:
        return np.zeros((k, k), dtype=int)
    return confusion_matrix(y, pred, labels=CLASSES)


def segment_scores(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """(macro F1 over the classes present in the segment, accuracy); nan for an empty segment."""
    if len(y) == 0:
        return float("nan"), float("nan")
    conf = confusion_matrix(y, pred, labels=CLASSES)
    tp, rows, cols = np.diag(conf), conf.sum(axis=1), conf.sum(axis=0)
    present = rows > 0
    f1 = 2 * tp[present] / (rows[present] + cols[present])
    return float(f1.mean()), float(tp.sum() / conf.sum())


def nova2_scores(y: np.ndarray, pred: np.ndarray) -> tuple[int, float, float]:
    """(number of NOVA 2 products, NOVA 2 recall, NOVA 2 F1)."""
    conf = confusion(y, pred)
    j = list(CLASSES).index(2)
    row, col, tp = conf[j].sum(), conf[:, j].sum(), conf[j, j]
    return int(row), (tp / row if row else float("nan")), (2 * tp / (row + col) if row + col else float("nan"))


def format_block(name: str, r: dict) -> str:
    lo, hi = r["ci"]
    lines = [
        f"--- {name} ---",
        f"Macro F1:  {r['macro_f1']:.3f}  (95% CI {lo:.3f}-{hi:.3f})",
        f"Accuracy:  {r['accuracy']:.3f}",
        f"MCC:       {r['mcc']:.3f}",
        f"Log loss:  {r['log_loss']:.3f}",
        f"Brier:     {r['brier']:.3f}",
        f"ECE top:   {r['ece_top']:.3f}   ECE mid: {r['ece_mid']:.3f}",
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


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="rehearsal on the development set")
    mode.add_argument("--final", action="store_true", help="the one-time evaluation on the test set")
    args = parser.parse_args()
    dry_run = args.dry_run

    commit = "not checked (dry run)" if dry_run else check_final_allowed()
    if dry_run:
        report, errors_path, pred_prefix = DRY_DIR / "dry_run_results.txt", DRY_DIR / "dry_run_confident_errors.csv", "dry_run_"
        out_pred_dir = DRY_DIR
    else:
        report, errors_path, pred_prefix = FINAL_REPORT, FINAL_ERRORS, "test_"
        out_pred_dir = PRED_DIR
    where = "development folds 1-4 -> development fold 0 (DRY RUN, test set not used)" if dry_run \
        else "whole development set -> test set (FINAL)"

    params = load_params()
    print(f"Mode: {where}")
    print("Loading data...")
    train, ev = split_data(dry_run)
    print(f"Training: {len(train):,} products. Evaluation: {len(ev):,} products.")
    y = ev["nova_group"].to_numpy()

    # 1. Predictions of every declared model.
    probas = {}
    for name, (model, features, _) in BASELINES.items():
        print(f"Training {name}...")
        probas[name] = fit_predict(model, train, ev, features)
    for set_name, features in FEATURE_SETS.items():
        name = f"lgbm_{set_name}"
        print(f"Training {name} ({len(features)} features, a few minutes)...")
        probas[name] = fit_predict(make_model(params), train, ev, features)
        probas[f"{name}_recal"] = recalibrate(name, train, probas[name])

    out_pred_dir.mkdir(parents=True, exist_ok=True)
    for name, p in probas.items():
        out = ev[["code", "group_id", "nova_group"]].copy()
        for j, c in enumerate(CLASSES):
            out[f"p{c}"] = p[:, j]
        out.to_parquet(out_pred_dir / f"{pred_prefix}{name}.parquet", index=False)

    # 2. Overall metrics.
    print("Computing metrics (bootstrap on groups)...")
    results = {name: metrics(ev, p) for name, p in probas.items()}
    summary = [f"{'Model':<24}{'macro F1':>9}{'95% CI':>15}{'accuracy':>10}{'MCC':>7}"
               f"{'log loss':>10}{'Brier':>8}{'ECE top':>9}{'ECE mid':>9}"]
    for name, r in results.items():
        lo, hi = r["ci"]
        summary.append(
            f"{name:<24}{r['macro_f1']:>9.3f}{f'{lo:.3f}-{hi:.3f}':>15}{r['accuracy']:>10.3f}{r['mcc']:>7.3f}"
            f"{r['log_loss']:>10.3f}{r['brier']:>8.3f}{r['ece_top']:>9.3f}{r['ece_mid']:>9.3f}"
        )

    # 3. Paired comparisons (decision rule of section 3).
    print("Paired comparisons...")
    comp = [f"{'X':<20}{'Y':<21}{'X - Y':>8}{'95% CI':>18}  verdict / question"]
    for x, y_name, question in COMPARISONS + EXTRA_COMPARISONS:
        c = compare(ev, probas[x], probas[y_name])
        lo, hi = c["ci"]
        comp.append(f"{x:<20}{y_name:<21}{c['diff']:>+8.3f}{f'{lo:+.3f} to {hi:+.3f}':>18}  "
                    f"{c['verdict']} / {question}")

    # 4. Segments (section 6).
    print("Segments...")
    preds = {name: CLASSES[p.argmax(axis=1)] for name, p in probas.items()}
    twin = table_hash(ev).isin(set(table_hash(train))).to_numpy()
    unknown = (ev["food_group_label"] == "unknown").to_numpy()
    with_ingredients = (ev["ingredients_n"] >= 1).to_numpy()

    def seg_header(first: str) -> str:
        return f"{first:<34}{'products':>9}" + "".join(f"{m.replace('lgbm_', ''):>19}" for m in SEGMENT_MODELS)

    def seg_row(label: str, mask: np.ndarray) -> str:
        cells = []
        for m in SEGMENT_MODELS:
            f1, acc = segment_scores(y[mask], preds[m][mask])
            cells.append(f"{f'{f1:.3f} / {acc:.3f}':>19}")
        return f"{label:<34}{mask.sum():>9,}" + "".join(cells)

    seg_main = [seg_header("Segment"),
                seg_row("all", np.ones(len(ev), dtype=bool)),
                seg_row("nutrient twin in training data", twin),
                seg_row("no nutrient twin", ~twin),
                seg_row("food group 'unknown'", unknown),
                seg_row("food group known", ~unknown)]

    twin_table = [f"{'Model':<24}{'with twin':>11}{'without twin':>14}{'gap':>8}"]
    for name in results:
        f_w, f_wo = (macro_f1_from_confusion(confusion(y[m], preds[name][m])) if m.any() else float("nan")
                     for m in (twin, ~twin))
        twin_table.append(f"{name:<24}{f_w:>11.3f}{f_wo:>14.3f}{f_w - f_wo:>+8.3f}")

    circ = [f"{'Model':<16}" + f"{'all evaluated products':>34}" + f"{'>= 1 recognized ingredient':>34}",
            f"{'':<16}" + f"{'NOVA 2':>10}{'recall':>12}{'F1':>12}" * 2]
    for name in CIRCULARITY_MODELS:
        cells = ""
        for mask in [np.ones(len(ev), dtype=bool), with_ingredients]:
            n2, rec, f1 = nova2_scores(y[mask], preds[name][mask])
            cells += f"{n2:>10,}{rec:>12.3f}{f1:>12.3f}"
        circ.append(f"{name:<16}{cells}")

    cats = ev["food_category_label"]
    counts = cats.value_counts()
    big = counts[counts >= MIN_CATEGORY].index
    cat_rows = [seg_header("Hybrid category")]
    for cat in sorted(big):
        cat_rows.append(seg_row(cat[:33], (cats == cat).to_numpy()))

    # 5. Confident errors (section 8), from the recalibrated B2_full.
    p = probas["lgbm_B2_full_recal"]
    conf_mask = (p.max(axis=1) >= CONFIDENT) & (preds["lgbm_B2_full_recal"] != y)
    errors = ev.loc[conf_mask, ["code", "group_id", "nova_group", "food_group_label",
                                "food_category_label", "ingredients_n"]].copy()
    errors = errors.rename(columns={"food_group_label": "food_group", "food_category_label": "food_category"})
    errors["predicted"] = preds["lgbm_B2_full_recal"][conf_mask]
    errors["probability"] = p.max(axis=1)[conf_mask].round(3)
    errors["nova4_predicted_lower_label"] = (errors["predicted"] == 4) & (errors["nova_group"] < 4)
    errors = errors.sort_values(["nova4_predicted_lower_label", "probability"], ascending=False)
    errors.to_csv(errors_path, index=False)

    header = [
        "Final evaluation" + (" - DRY RUN (development fold 0, NOT the test set)" if dry_run else " on the test set"),
        "=" * 72,
        f"Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"Commit: {commit}",
        f"Data: {where}",
        f"Training products: {len(train):,}. Evaluation products: {len(ev):,}.",
        f"LightGBM: tuned hyperparameters {params}, class_weight='balanced', random_state={SEED}.",
        "_recal = recalibrated (logistic regression on the 4 log-probabilities, fitted on the",
        "         out-of-fold predictions of the training data; protocol entry 2026-12-02).",
        "95% CI = bootstrap on groups (1,000 draws). Comparisons: paired bootstrap,",
        "X beats Y if the interval of the difference in macro F1 excludes 0.",
        "",
        *summary,
        "",
        "Paired comparisons (macro F1)",
        *comp,
        "",
        "Segments (section 6): macro F1 over the classes present in the segment / accuracy",
        "(twin = same 8 nutrients, rounded to 2 decimals, as a product of the training data)",
        *seg_main,
        "",
        "Macro F1 (4 classes) with / without a nutrient twin in the training data",
        *twin_table,
        "",
        "NOVA 2 circularity check: does the category add a real signal on NOVA 2, or the",
        "Open Food Facts rule that assigns NOVA 2 from the category when ingredients are missing?",
        *circ,
        "",
        f"Hybrid categories with at least {MIN_CATEGORY} evaluation products: macro F1 (classes present) / accuracy",
        *cat_rows,
        "",
        f"Confident errors of lgbm_B2_full_recal (probability >= {CONFIDENT} for a class other than the label):",
        f"{len(errors):,} products, of which {int(errors['nova4_predicted_lower_label'].sum()):,} with NOVA 4 "
        f"predicted and a lower label; list in {errors_path.relative_to(ROOT).as_posix()}",
        "",
        "Per-model details",
        "",
    ]
    text = "\n".join(header) + "\n" + "\n".join(format_block(n, r) for n, r in results.items())
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    print()
    print("\n".join(header))
    print(f"Full report: {report.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()