"""Sanity checks on the feature table (end of step 3)."""
import duckdb

FEATURES = "data/processed/features.parquet"
REPORT = "reports/features_check.txt"

con = duckdb.connect()
con.execute(f"CREATE VIEW f AS SELECT * FROM '{FEATURES}'")

sections = []

# 1. Missing values, min and max of every column
summary = con.execute("SUMMARIZE SELECT * FROM f").df()
sections.append((
    "1. Column summary (missing %, min, max)",
    summary[["column_name", "null_percentage", "min", "max"]].to_string(index=False),
))

# 2. Consistency of computed features
# Energy shares below 80% can be legitimate (alcohol, fiber); above 120% means bad data
ratios = con.execute("""
    SELECT
        COUNT(*) FILTER (WHERE sugars_to_carbs > 1) AS sugars_above_carbs,
        COUNT(*) FILTER (WHERE satfat_to_fat > 1) AS satfat_above_fat,
        COUNT(*) FILTER (WHERE energy_from_fat + energy_from_carbs + energy_from_proteins > 1.2)
            AS energy_shares_above_120pct,
        COUNT(*) FILTER (WHERE energy_from_fat + energy_from_carbs + energy_from_proteins < 0.8)
            AS energy_shares_below_80pct
    FROM f
""").df()
sections.append(("2. Computed features out of range", ratios.T.to_string(header=False)))

# 3. Labeled products per hybrid category (smallest first)
per_category = con.execute("""
    SELECT
        food_category,
        COUNT(*) AS n_products,
        COUNT(nova_group) AS n_labeled,
        round(100.0 * COUNT(nova_group) / COUNT(*), 1) AS pct_labeled,
        COUNT(*) FILTER (WHERE nova_group = 1) AS nova_1,
        COUNT(*) FILTER (WHERE nova_group = 2) AS nova_2,
        COUNT(*) FILTER (WHERE nova_group = 3) AS nova_3,
        COUNT(*) FILTER (WHERE nova_group = 4) AS nova_4
    FROM f
    GROUP BY food_category
    ORDER BY n_labeled
""").df()
sections.append(("3. Labeled products per category", per_category.to_string(index=False)))

text = "\n\n".join(f"{title}\n{'=' * len(title)}\n{body}" for title, body in sections)
with open(REPORT, "w", encoding="utf-8") as fh:
    fh.write(text)
print(text)