"""Create the held-out test set, once, by product group.

Implements section 2 of docs/evaluation_protocol.md:
- population: labelled products of data/processed/features.parquet;
- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on group_id,
  stratified by NOVA group; the first fold is the test set (~20%);
- outputs: data/splits/test_codes.csv (barcodes of the test set) and
  reports/split_summary.txt (sizes, NOVA distribution, leakage check).

The split is deterministic: rows are sorted by barcode before splitting, so the
same input always gives the same test set. If test_codes.csv already exists,
the script refuses to overwrite it with a different test set.

Usage (from the repository root):
    python src/split.py
"""

from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"
SPLIT_DIR = ROOT / "data" / "splits"
TEST_CODES = SPLIT_DIR / "test_codes.csv"
SUMMARY = ROOT / "reports" / "split_summary.txt"

N_SPLITS = 5
SEED = 42
EXPECTED_LABELLED = 296_806  # from docs/evaluation_protocol.md, section 1


def load_labelled() -> tuple[pd.DataFrame, list[str]]:
    """Return labelled products (code, group_id, nova_group) and all column names."""
    path = FEATURES.as_posix()
    con = duckdb.connect()
    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{path}')"
    ).df()["column_name"].tolist()

    missing = {"code", "group_id", "nova_group"} - set(columns)
    if missing:
        raise KeyError(f"Missing columns in features.parquet: {sorted(missing)}")

    # ORDER BY code: DuckDB reads in parallel, so without it the row order
    # (and therefore the shuffled split) could change from one run to the next.
    df = con.execute(
        f"""
        SELECT CAST(code AS VARCHAR) AS code,
               group_id,
               CAST(nova_group AS INTEGER) AS nova_group
        FROM read_parquet('{path}')
        WHERE nova_group IS NOT NULL
        ORDER BY code
        """
    ).df()
    con.close()
    return df, columns


def check_input(df: pd.DataFrame) -> None:
    """Stop early if the population does not look like the one in the protocol."""
    if df["code"].duplicated().any():
        raise ValueError("Duplicate barcodes among labelled products.")
    if df["group_id"].isna().any():
        raise ValueError("Some labelled products have no group_id.")
    unexpected = set(df["nova_group"].unique()) - {1, 2, 3, 4}
    if unexpected:
        raise ValueError(f"Unexpected NOVA values: {sorted(unexpected)}")
    if len(df) != EXPECTED_LABELLED:
        print(
            f"WARNING: {len(df):,} labelled products, protocol says "
            f"{EXPECTED_LABELLED:,}. Check before using this split."
        )


def make_split(df: pd.DataFrame) -> pd.Series:
    """Return a boolean Series: True for products in the test set (fold 0)."""
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    _, test_idx = next(sgkf.split(df, y=df["nova_group"], groups=df["group_id"]))
    is_test = pd.Series(False, index=df.index)
    is_test.iloc[test_idx] = True
    return is_test


def check_no_leak(df: pd.DataFrame, is_test: pd.Series) -> None:
    """No group_id may appear on both sides of the split."""
    shared = set(df.loc[is_test, "group_id"]) & set(df.loc[~is_test, "group_id"])
    if shared:
        raise AssertionError(f"{len(shared)} group_id values are in both dev and test.")


def protect_existing(test_codes: pd.Series) -> None:
    """Refuse to silently replace an existing, different test set."""
    if not TEST_CODES.exists():
        return
    old = pd.read_csv(TEST_CODES, dtype={"code": str})["code"]
    if set(old) != set(test_codes):
        raise RuntimeError(
            f"{TEST_CODES.relative_to(ROOT)} already exists and differs from the new "
            "split. The test set must not change. If the change is intended, delete "
            "the file and record the reason in docs/evaluation_protocol.md (Changes)."
        )


def nova_table(df: pd.DataFrame, is_test: pd.Series) -> str:
    """Counts and shares of each NOVA group in dev and test."""
    lines = [f"{'NOVA':<6}{'dev n':>10}{'dev %':>9}{'test n':>10}{'test %':>9}"]
    dev_counts = df.loc[~is_test, "nova_group"].value_counts().sort_index()
    test_counts = df.loc[is_test, "nova_group"].value_counts().sort_index()
    for nova in range(1, 5):
        d, t = dev_counts.get(nova, 0), test_counts.get(nova, 0)
        lines.append(
            f"{nova:<6}{d:>10,}{100 * d / dev_counts.sum():>8.1f}%"
            f"{t:>10,}{100 * t / test_counts.sum():>8.1f}%"
        )
    return "\n".join(lines)


def write_summary(df: pd.DataFrame, is_test: pd.Series, columns: list[str]) -> str:
    n, n_test = len(df), int(is_test.sum())
    n_groups = df["group_id"].nunique()
    n_groups_test = df.loc[is_test, "group_id"].nunique()
    text = "\n".join(
        [
            "Test split summary",
            "==================",
            f"Source: {FEATURES.relative_to(ROOT).as_posix()}",
            f"Method: StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
            f"random_state={SEED}) on group_id, stratified by nova_group; fold 0 = test.",
            "Rows sorted by barcode before splitting (deterministic).",
            "",
            f"Labelled products: {n:,}",
            f"Development set:   {n - n_test:,} ({100 * (n - n_test) / n:.1f}%)",
            f"Test set:          {n_test:,} ({100 * n_test / n:.1f}%)",
            "",
            f"Groups (group_id): {n_groups:,}",
            f"  in development:  {n_groups - n_groups_test:,}",
            f"  in test:         {n_groups_test:,}",
            "  shared:          0 (checked)",
            "",
            "NOVA distribution",
            nova_table(df, is_test),
            "",
            "Column ingredients_n in features.parquet (needed for the NOVA 2 "
            f"circularity check, never a model feature): "
            f"{'yes' if 'ingredients_n' in columns else 'NO'}",
            "",
        ]
    )
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    df, columns = load_labelled()
    check_input(df)

    is_test = make_split(df)
    check_no_leak(df, is_test)

    test_codes = df.loc[is_test, "code"].sort_values()
    protect_existing(test_codes)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    test_codes.to_frame().to_csv(TEST_CODES, index=False)

    print(write_summary(df, is_test, columns))
    print(f"Written: {TEST_CODES.relative_to(ROOT).as_posix()}")
    print(f"Written: {SUMMARY.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
