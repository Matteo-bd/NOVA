"""Nutrient twins: products with exactly the same nutrition table in different groups.

Diagnostic for the tuning results: LightGBM keeps improving with more complex
trees (up to 511 leaves). One possible reason is memorization: if many products
in different groups share the exact same nutrition table (same recipe sold under
another name or brand, store brands from the same factory), a very complex model
can recognize the table and copy the NOVA of its twin seen in training, instead
of learning a general signature of processing.

Development set only; the test set is never used.
Output: reports/nutrient_twins.txt

Usage (from the repository root):
    python src/check_twins.py
"""

import pandas as pd

from cv import N_SPLITS, NUTRIENTS, ROOT, load_dev, make_folds

REPORT = ROOT / "reports" / "nutrient_twins.txt"
KEY_COLUMNS = [c for c in NUTRIENTS if c != "fiber_missing"]  # the 8 nutrients


def main() -> None:
    print("Loading development set...")
    df = load_dev()
    print("Building the same grouped folds as the models (about a minute)...")
    df["fold"] = make_folds(df)

    # One identifier per nutrition table (rounded to 2 decimals; missing fiber counts as a value).
    df["table"] = pd.util.hash_pandas_object(df[KEY_COLUMNS].round(2), index=False).to_numpy()

    per_table = df.groupby("table").agg(
        n=("code", "size"),
        n_groups=("group_id", "nunique"),
        n_nova=("nova_group", "nunique"),
    )
    df = df.join(per_table, on="table")

    # Twin in another fold = same table, seen by the model when this product is predicted.
    same_fold = df.groupby(["table", "fold"])["code"].transform("size")
    df["twin_other_fold"] = (df["n"] - same_fold) > 0
    df["twin_other_group"] = df["n_groups"] > 1

    n = len(df)
    tw = df[df["twin_other_fold"]]
    lines = [
        "Nutrient twins - development set",
        "================================",
        f"Products: {n:,}. Table = the 8 nutrients rounded to 2 decimals.",
        "",
        f"Distinct nutrition tables:                {df['table'].nunique():,}",
        f"Products sharing their table with another group: "
        f"{df['twin_other_group'].sum():,} ({100 * df['twin_other_group'].mean():.1f}%)",
        f"Products with a twin in another fold (seen in training when predicted): "
        f"{len(tw):,} ({100 * len(tw) / n:.1f}%)",
        f"  of which all products with this table have the same NOVA: "
        f"{(tw['n_nova'] == 1).sum():,} ({100 * (tw['n_nova'] == 1).mean():.1f}%)",
        "",
        "Share of products with a twin in another fold, by NOVA:",
    ]
    for nova, share in df.groupby("nova_group")["twin_other_fold"].mean().items():
        lines.append(f"  NOVA {nova}: {100 * share:.1f}%")

    lines += ["", "20 most frequent tables (n = products, groups, NOVA shares):"]
    top = per_table.sort_values("n", ascending=False).head(20)
    for table, row in top.iterrows():
        sub = df[df["table"] == table]
        values = ", ".join(f"{c}={sub[c].iloc[0]:g}" for c in KEY_COLUMNS)
        nova = sub["nova_group"].value_counts(normalize=True).sort_index()
        nova_txt = " ".join(f"N{k}:{100 * v:.0f}%" for k, v in nova.items())
        lines.append(f"  n={row['n']:>5,} groups={row['n_groups']:>5,}  {nova_txt:<24} {values}")

    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"Written: {REPORT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()