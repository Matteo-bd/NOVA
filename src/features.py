"""Build model features from the clean dataset (step 3)."""
import duckdb

SOURCE = "data/processed/off_france_clean.parquet"
OUTPUT = "data/processed/features.parquet"

NUTRIENTS = ["energy_kcal", "fat", "saturated_fat", "carbohydrates",
             "sugars", "fiber", "proteins", "salt"]

# Level-2 subgroups whose name encodes ingredient information: collapsed to level 1
INGREDIENT_SUBGROUPS = ["en:sweetened-beverages", "en:artificially-sweetened-beverages",
                        "en:unsweetened-beverages"]
MIN_SUBGROUP_SIZE = 500

# Below this macro-based energy (kcal), the energy gap is rounding noise
MIN_KCAL_FOR_GAP = 10

excluded = ", ".join(f"'{s}'" for s in INGREDIENT_SUBGROUPS)

con = duckdb.connect()

# Text normalization for grouping: lowercase, no accents, punctuation -> single space
con.execute(r"""
CREATE MACRO norm(s) AS
    nullif(trim(regexp_replace(lower(strip_accents(s)), '[^a-z0-9]+', ' ', 'g')), '')
""")

con.execute(f"""
COPY (
    WITH base AS (
        SELECT *,
               food_groups_tags[1] AS level1,
               food_groups_tags[2] AS level2,
               9 * fat + 4 * carbohydrates + 4 * proteins AS macro_kcal
        FROM '{SOURCE}'
    ),
    subgroup_sizes AS (
        SELECT level2, COUNT(*) AS n_subgroup
        FROM base WHERE level2 IS NOT NULL
        GROUP BY level2
    )
    SELECT
        -- Identifiers and target
        code, product_name, brands, stores_tags, nova_group,

        -- Nutrients per 100 g, rounded
        {", ".join(f"round({col}, 2) AS {col}" for col in NUTRIENTS)},
        fiber_missing,

        -- Food category: level 1 (12 groups) and hybrid level 1 / level 2
        replace(coalesce(level1, 'unknown'), 'en:', '') AS food_group,
        replace(CASE
            WHEN level2 IS NULL OR level2 IN ({excluded}) OR n_subgroup < {MIN_SUBGROUP_SIZE}
            THEN coalesce(level1, 'unknown')
            ELSE level2
        END, 'en:', '') AS food_category,

        -- Ratios
        CASE WHEN carbohydrates > 0 THEN round(sugars / carbohydrates, 3) END AS sugars_to_carbs,
        CASE WHEN fat > 0 THEN round(saturated_fat / fat, 3) END AS satfat_to_fat,

        -- Share of macronutrient energy (always between 0 and 1, sums to 1)
        CASE WHEN macro_kcal > 0 THEN round(9 * fat / macro_kcal, 3) END AS energy_from_fat,
        CASE WHEN macro_kcal > 0 THEN round(4 * carbohydrates / macro_kcal, 3) END AS energy_from_carbs,
        CASE WHEN macro_kcal > 0 THEN round(4 * proteins / macro_kcal, 3) END AS energy_from_proteins,

        -- Relative gap between declared and macro-based energy
        -- > 0: alcohol, fiber; < 0: polyols; undefined for near-zero energy (rounding noise)
        CASE WHEN macro_kcal >= {MIN_KCAL_FOR_GAP}
             THEN round((energy_kcal - macro_kcal) / macro_kcal, 3) END AS energy_gap,

        salt = 0 AS no_salt,

        -- Group identifier for the split: same normalized name and first brand = same product
        coalesce(
            norm(product_name) || ' | ' || norm(split_part(brands, ',', 1)),
            code
        ) AS group_id,

        -- Ingredient-based columns: comparative variant only, never in the main model
        ingredients_n, additives_n
    FROM base
    LEFT JOIN subgroup_sizes USING (level2)
) TO '{OUTPUT}' (FORMAT parquet)
""")

n_rows, n_labeled, n_categories, n_groups = con.execute(f"""
    SELECT COUNT(*), COUNT(nova_group), COUNT(DISTINCT food_category), COUNT(DISTINCT group_id)
    FROM '{OUTPUT}'
""").fetchall()[0]

print(f"Products: {n_rows:,} (of which labeled: {n_labeled:,})")
print(f"Food categories (hybrid): {n_categories}")
print(f"Product groups for the split: {n_groups:,}")