"""Data quality audit of NOVA-labeled French products (step 2)."""
from pathlib import Path
import duckdb

DATA = "data/processed/off_france.parquet"
NUTRIENTS = ["energy_kcal", "fat", "saturated_fat", "carbohydrates",
             "sugars", "fiber", "proteins", "salt"]

con = duckdb.connect()

# Load labeled products into memory, with duplicate counters
con.execute(f"""
    CREATE TABLE labeled AS
    SELECT code, product_name, brands, nova_group, obsolete, nutrition_data_per,
           {", ".join(NUTRIENTS)},
           COUNT(*) OVER (PARTITION BY code) AS n_same_code,
           COUNT(*) OVER (PARTITION BY lower(product_name), lower(brands)) AS n_same_name_brand
    FROM '{DATA}'
    WHERE nova_group IS NOT NULL
""")


def count(condition):
    """Number and share of labeled products matching a SQL condition."""
    n, total = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {condition}), COUNT(*) FROM labeled"
    ).fetchall()[0]
    return f"{n:>9,} ({n / total:.1%})"


lines = []

lines.append("=== 1. Missing values per nutrient")
for col in NUTRIENTS:
    lines.append(f"  {col:<26}{count(f'{col} IS NULL')}")
all_present = " AND ".join(f"{col} IS NOT NULL" for col in NUTRIENTS)
lines.append(f"  {'all 8 nutrients present':<26}{count(all_present)}")

lines.append("\n=== 2. Impossible or suspicious values")
grams = [col for col in NUTRIENTS if col != "energy_kcal"]
energy_formula = "9 * fat + 4 * carbohydrates + 4 * proteins + 2 * coalesce(fiber, 0)"
checks = {
    "negative value": " OR ".join(f"{col} < 0" for col in NUTRIENTS),
    "nutrient above 100 g": " OR ".join(f"{col} > 100" for col in grams),
    "energy above 900 kcal": "energy_kcal > 900",
    "sugars > carbohydrates": "sugars > carbohydrates",
    "saturated fat > fat": "saturated_fat > fat",
    "macros sum above 100 g": "fat + carbohydrates + proteins + coalesce(fiber, 0) + salt > 100",
    "energy inconsistent": f"abs(energy_kcal - ({energy_formula})) > greatest(50, 0.3 * energy_kcal)",
}
for label, condition in checks.items():
    lines.append(f"  {label:<26}{count(condition)}")

lines.append("\n=== 3. Duplicates and other flags")
lines.append(f"  {'duplicated barcode':<26}{count('n_same_code > 1')}")
lines.append(f"  {'same name and brand':<26}"
             f"{count('n_same_name_brand > 1 AND product_name IS NOT NULL AND brands IS NOT NULL')}")
lines.append(f"  {'obsolete product':<26}{count('obsolete')}")
lines.append(f"  {'nutrition given per serving':<26}{count(chr(39).join(['nutrition_data_per = ', 'serving', '']))}")

report = "\n".join(lines)
print(report)
Path("reports/audit.txt").write_text(report, encoding="utf-8")