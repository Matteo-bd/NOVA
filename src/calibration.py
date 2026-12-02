"""Calibration of the LightGBM probabilities, on the development set (section 3 of the protocol).

A model is calibrated if its probabilities mean what they say: among products
given a 0.8 probability of NOVA 4, about 80% should really be NOVA 4. Step 7
scores unlabeled products with these probabilities, so they must be checked.

The models are trained with class_weight="balanced": rare classes (NOVA 2) count
more, frequent ones (NOVA 4) count less. This helps macro F1, but the model then
learns probabilities as if the four classes were equally frequent, so it is
expected to overestimate rare classes and underestimate NOVA 4.

This script reads the out-of-fold predictions of src/lgbm_ablations.py (nothing
is retrained) and reports, for lgbm_B2_full and lgbm_A_full:
- mean predicted probability of each class vs its actual share;
- reliability tables (10 bins of predicted probability) and the expected
  calibration error (ECE), per class (one class vs the rest) and for the
  predicted class (top-label);
- "ECE mid": the same error, restricted to uncertain products (probability of
  the class between 0.1 and 0.9), where most of the miscalibration lies and
  where step 7 needs the probabilities most;
- the same after two corrections:
  * prior: multiply each probability by the share of its class in the training
    folds, then renormalize. In theory, this fully undoes the class weights;
    nothing is fitted;
  * fitted: a small multinomial logistic regression that takes the 4
    log-probabilities and returns 4 corrected probabilities (20 parameters). It
    learns from the data how much correction is needed. Cross-fitted: the
    corrector applied to fold k is fitted on the other 4 folds only.
  The predicted class can change too, so macro F1 and accuracy are reported for
  all three versions.

Runs on the development set only; the test set is never used.
Requires the predictions of src/lgbm_ablations.py.

Outputs: reports/calibration_cv.txt and reports/figures/calibration_reliability.png.

Usage (from the repository root):
    python src/calibration.py
"""

import matplotlib

matplotlib.use("Agg")  # write the figure to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

from cv import CLASSES, N_SPLITS, ROOT, load_dev, load_oof, macro_f1_from_confusion, make_folds

REPORT = ROOT / "reports" / "calibration_cv.txt"
FIGURE = ROOT / "reports" / "figures" / "calibration_reliability.png"
MODELS = ["lgbm_B2_full", "lgbm_A_full"]
FIGURE_MODEL = "lgbm_B2_full"
N_BINS = 10
MIN_BIN = 50  # bins with fewer products are not drawn (too noisy)
MID = (0.1, 0.9)  # "uncertain" range of a class probability, for ECE mid
VERSIONS = ["raw", "prior", "fitted"]


def prior_correct(proba: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Undo class_weight='balanced': multiply by the class shares of the training folds, renormalize.

    The shares are taken on the training folds of each fold, like everything the
    model learned, so no information from the predicted products is used.
    """
    out = np.empty_like(proba)
    for k in range(N_SPLITS):
        train, val = folds != k, folds == k
        share = np.array([(y[train] == c).mean() for c in CLASSES])
        q = proba[val] * share
        out[val] = q / q.sum(axis=1, keepdims=True)
    return out


def fitted_correction(proba: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Cross-fitted recalibration: logistic regression on the log-probabilities.

    For each fold k, the corrector is fitted on the out-of-fold predictions and
    labels of the other folds, then applied to fold k: the labels of fold k are
    never used to correct fold k.
    """
    x = np.log(np.clip(proba, 1e-6, 1.0))
    out = np.empty_like(proba)
    for k in range(N_SPLITS):
        train, val = folds != k, folds == k
        corrector = LogisticRegression(max_iter=1000).fit(x[train], y[train])
        cols = [list(corrector.classes_).index(c) for c in CLASSES]
        out[val] = corrector.predict_proba(x[val])[:, cols]
    return out


def reliability(p: np.ndarray, hit: np.ndarray) -> pd.DataFrame:
    """Bins of predicted probability: number of products, mean predicted, observed frequency."""
    bins = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
    t = pd.DataFrame({"bin": bins, "p": p, "hit": hit.astype(float)})
    t = t.groupby("bin").agg(n=("p", "size"), predicted=("p", "mean"), observed=("hit", "mean"))
    return t.reset_index()


def ece(table: pd.DataFrame) -> float:
    """Expected calibration error: average gap |predicted - observed|, weighted by bin size."""
    return float((table["n"] / table["n"].sum() * (table["predicted"] - table["observed"]).abs()).sum())


def summarize(y: np.ndarray, proba: np.ndarray) -> dict:
    """Classification and calibration metrics of one set of probabilities."""
    pred = CLASSES[proba.argmax(axis=1)]
    onehot = (y[:, None] == CLASSES[None, :]).astype(float)
    tables = {c: reliability(proba[:, j], y == c) for j, c in enumerate(CLASSES)}
    top = reliability(proba.max(axis=1), pred == y)
    mid = {}
    for j, c in enumerate(CLASSES):
        m = (proba[:, j] >= MID[0]) & (proba[:, j] <= MID[1])
        mid[c] = (ece(reliability(proba[m, j], y[m] == c)), int(m.sum()))
    return {
        "macro_f1": macro_f1_from_confusion(confusion_matrix(y, pred, labels=CLASSES)),
        "accuracy": accuracy_score(y, pred),
        "log_loss": log_loss(y, proba, labels=CLASSES),
        "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
        "mean_proba": proba.mean(axis=0),
        "pred_share": np.array([(pred == c).mean() for c in CLASSES]),
        "ece": {c: ece(t) for c, t in tables.items()},
        "ece_top": ece(top),
        "ece_mid": float(np.mean([v[0] for v in mid.values()])),
        "mid": mid,
        "tables": tables,
        "top": top,
    }


def format_table(t: pd.DataFrame) -> list[str]:
    lines = [f"    {'bin':<11}{'products':>10}{'predicted':>11}{'observed':>10}{'gap':>8}"]
    for _, r in t.iterrows():
        lo = int(r["bin"]) / N_BINS
        lines.append(
            f"    {f'{lo:.1f}-{lo + 1 / N_BINS:.1f}':<11}{int(r['n']):>10,}{r['predicted']:>11.3f}"
            f"{r['observed']:>10.3f}{r['observed'] - r['predicted']:>+8.3f}"
        )
    return lines


def plot(results: dict, name: str) -> None:
    """Reliability curves of one model, one panel per NOVA class, before and after correction."""
    styles = {
        "as trained (class-weighted)": ("raw", "#257de0", "o"),
        "prior correction": ("prior", "#f47230", "s"),
        "fitted correction": ("fitted", "#00b894", "^"),
    }
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(14, 4), sharey=True)
    for ax, c in zip(axes, CLASSES):
        ax.plot([0, 1], [0, 1], color="#9c9c9c", linestyle="--", linewidth=1, label="perfect calibration")
        for label, (version, color, marker) in styles.items():
            t = results[name][version]["tables"][c]
            t = t[t["n"] >= MIN_BIN]
            ax.plot(t["predicted"], t["observed"], color=color, marker=marker, markersize=5,
                    linewidth=2, label=label)
        ax.set_title(f"NOVA {c}", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted probability")
        ax.grid(color="#e5e5e5", linewidth=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("observed share of the class")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(f"Reliability curves, {name}, out-of-fold predictions on the development set "
                 f"(bins with at least {MIN_BIN} products)", fontsize=11)
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    print("Loading development set...")
    df = load_dev()
    y = df["nova_group"].to_numpy()
    print(f"{len(df):,} products. Building the grouped folds (about a minute)...")
    folds = make_folds(df)
    share = np.array([(y == c).mean() for c in CLASSES])

    results = {}
    for name in MODELS:
        print(f"Calibration of {name}...")
        raw = load_oof(name, df)
        results[name] = {
            "raw": summarize(y, raw),
            "prior": summarize(y, prior_correct(raw, y, folds)),
            "fitted": summarize(y, fitted_correction(raw, y, folds)),
        }

    head = f"{'Model':<15}{'version':<12}{'macro F1':>9}{'accuracy':>10}{'log loss':>10}{'Brier':>8}{'ECE top':>9}{'ECE mid':>9}" + "".join(
        f"{f'ECE {c}':>8}" for c in CLASSES
    )
    summary = [head]
    shares = [
        f"{'Model':<15}{'version':<12}" + "".join(f"{f'NOVA {c}':>9}" for c in CLASSES),
        f"{'real share':<27}" + "".join(f"{s:>9.3f}" for s in share),
    ]
    details = []
    for name in MODELS:
        for version in VERSIONS:
            r = results[name][version]
            summary.append(
                f"{name:<15}{version:<12}{r['macro_f1']:>9.3f}{r['accuracy']:>10.3f}{r['log_loss']:>10.3f}"
                f"{r['brier']:>8.3f}{r['ece_top']:>9.3f}{r['ece_mid']:>9.3f}" + "".join(f"{r['ece'][c]:>8.3f}" for c in CLASSES)
            )
            shares.append(f"{name:<15}{version:<12}" + "".join(f"{v:>9.3f}" for v in r["mean_proba"]))
            details.append(f"--- {name}, {version} ---")
            details.append("Share of products predicted in each class: " + ", ".join(
                f"NOVA {c} {v:.3f}" for c, v in zip(CLASSES, r["pred_share"])))
            for c in CLASSES:
                e_mid, n_mid = r["mid"][c]
                details.append(
                    f"  Probability of NOVA {c} (NOVA {c} vs the rest), ECE {r['ece'][c]:.3f}; "
                    f"ECE mid {e_mid:.3f} on {n_mid:,} products with a probability in {MID[0]}-{MID[1]}"
                )
                details += format_table(r["tables"][c])
            details.append(f"  Probability of the predicted class (top-label), ECE {r['ece_top']:.3f}")
            details += format_table(r["top"])
            details.append("")

    plot(results, FIGURE_MODEL)

    header = [
        "Calibration of the LightGBM probabilities - grouped cross-validation on the development set",
        "==========================================================================================",
        f"Development products: {len(df):,} (test set excluded, never used)",
        "Out-of-fold predictions of src/lgbm_ablations.py (class_weight='balanced'); nothing is retrained.",
        "raw    = probabilities as trained, with class weights",
        "prior  = prior correction: probabilities x class share in the training folds, renormalized",
        "fitted = logistic regression on the 4 log-probabilities, cross-fitted (fold k corrected",
        "         by a corrector fitted on the other 4 folds)",
        f"ECE = expected calibration error, {N_BINS} equal-width bins, weighted by bin size",
        "      (per class: probability of that class vs the rest; top: probability of the predicted class)",
        f"ECE mid = per-class ECE on uncertain products only (probability of the class in {MID[0]}-{MID[1]}),",
        "      averaged over the 4 classes",
        "",
        *summary,
        "",
        "Mean predicted probability of each class (a calibrated model matches the real share)",
        *shares,
        "",
        f"Figure: {FIGURE.relative_to(ROOT).as_posix()} ({FIGURE_MODEL})",
        "",
    ]
    text = "\n".join(header) + "\n" + "\n".join(details)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print()
    print("\n".join(header))
    print(f"Reliability tables in {REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()