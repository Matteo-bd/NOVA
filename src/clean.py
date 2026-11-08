"""Apply the step-2 cleaning rules to French Open Food Facts products (step 3)."""
from pathlib import Path
import duckdb

SOURCE = "data/processed/off_france.parquet"
OUTPUT = "data/processed/off_france_clean.parquet"

MANDATORY = ["energy_kcal", "fat", "saturated_fat", "carbohydrates", "sugars", "proteins", "salt"]
NUTRIENTS = MANDATORY + ["fiber"]
GRAMS = [col for col in NUTRIENTS if col != "energy_kcal"]

# Polyols (sugar alcohols used in sugar-free products) break the energy formula
POLYOLS = ["en:e420", "en:e421", "en:e953", "en:e965", "en:e966", "en:e967", "en:e968"]

con = duckdb.connect()

# Step A: convert nutrients to DOUBLE, drop obsolete products, deduplicate barcodes,
# then compute one flag (true/false) per cleaning rule
con.execute(f"""
CREATE TABLE flagged AS
WITH base AS (
    SELECT * EXCLUDE ({", ".join(NUTRIENTS)}),
           {", ".join(f"{col}::DOUBLE AS {col}" for col in NUTRIENTS)}
    FROM '{SOURCE}'
    WHERE NOT coalesce(obsolete, false)
),
dedup AS (
    SELECT * FROM base
    QUALIFY row_number() OVER (PARTITION BY code ORDER BY completeness DESC NULLS LAST) = 1
)
SELECT *,
    fiber IS NULL AS fiber_missing,

    NOT ({" AND ".join(f"{col} IS NOT NULL" for col in MANDATORY)}) AS flag_missing,

    coalesce(
        {" OR ".join(f"{col} < 0" for col in NUTRIENTS)}
        OR {" OR ".join(f"{col} > 100" for col in GRAMS)}
        OR energy_kcal > 900
        OR sugars > carbohydrates
        OR saturated_fat > fat
        OR fat + carbohydrates + proteins + coalesce(fiber, 0) + salt > 105,
    false) AS flag_impossible,

    coalesce(
        abs(energy_kcal - (9 * fat + 4 * carbohydrates + 4 * proteins + 2 * coalesce(fiber, 0)))
            > greatest(50, 0.3 * energy_kcal)
        AND NOT coalesce(list_contains(food_groups_tags, 'en:alcoholic-beverages'), false)
        AND NOT coalesce(list_has_any(additives_tags, {POLYOLS}), false),
    false) AS flag_energy
FROM dedup
""")

# Step B: count how many products each rule removes, applied one after the other
n_source = con.execute(f"SELECT COUNT(*) FROM '{SOURCE}'").fetchall()[0][0]
n_flagged = con.execute("SELECT COUNT(*) FROM flagged").fetchall()[0][0]

lines = [f"{'Products sold in France':<40}{n_source:>10,}",
         f"{'- obsolete or duplicated barcodes':<40}{n_source - n_flagged:>10,}"]

rules = [("- missing mandatory nutrients", "flag_missing"),
         ("- physically impossible values", "flag_impossible"),
         ("- inconsistent energy", "flag_energy")]
keep = "TRUE"
for label, flag in rules:
    n_removed = con.execute(f"SELECT COUNT(*) FROM flagged WHERE {keep} AND {flag}").fetchall()[0][0]
    lines.append(f"{label:<40}{n_removed:>10,}")
    keep += f" AND NOT {flag}"

# Step C: write the clean file, without the flag columns
con.execute(f"""
    COPY (SELECT * EXCLUDE (flag_missing, flag_impossible, flag_energy)
          FROM flagged WHERE {keep})
    TO '{OUTPUT}' (FORMAT parquet)
""")

n_clean, n_labeled = con.execute(f"SELECT COUNT(*), COUNT(nova_group) FROM '{OUTPUT}'").fetchall()[0]
lines.append(f"{'= clean products':<40}{n_clean:>10,}")
lines.append(f"{'  of which with a NOVA group':<40}{n_labeled:>10,}")

report = "\n".join(lines)
print(report)
Path("reports/cleaning_log.txt").write_text(report, encoding="utf-8")