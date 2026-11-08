"""Extract French products and useful columns from the Open Food Facts dump."""
import duckdb

SOURCE = "data/raw/food.parquet"
OUTPUT = "data/processed/off_france.parquet"

# Nutrients to extract: Open Food Facts name -> our column name
NUTRIENTS = {
    "energy-kcal": "energy_kcal",
    "fat": "fat",
    "saturated-fat": "saturated_fat",
    "carbohydrates": "carbohydrates",
    "sugars": "sugars",
    "fiber": "fiber",
    "proteins": "proteins",
    "salt": "salt",
}

# One SQL expression per nutrient: find it in the nested list, keep the value per 100 g
nutrient_columns = ",\n    ".join(
    f"struct_extract(list_filter(nutriments, lambda n: n.name = '{off_name}')[1], '100g') AS {col}"
    for off_name, col in NUTRIENTS.items()
)

query = f"""
COPY (
  SELECT
    code,
    coalesce(
      struct_extract(list_filter(product_name, lambda p: p.lang = 'fr')[1], 'text'),
      struct_extract(list_filter(product_name, lambda p: p.lang = 'en')[1], 'text'),
      struct_extract(product_name[1], 'text')
    ) AS product_name,
    brands, brands_tags, categories_tags, food_groups_tags, stores_tags,
    quantity, nutrition_data_per, no_nutrition_data, obsolete, completeness, unique_scans_n,
    nova_group, nutriscore_grade,
    {nutrient_columns},
    -- Ingredient-based columns: excluded from the main model (NOVA is computed from them),
    -- kept only for the comparative variant
    ingredients_n, additives_n, additives_tags, ingredients_tags
  FROM '{SOURCE}'
  WHERE list_contains(countries_tags, 'en:france')
) TO '{OUTPUT}' (FORMAT parquet)
"""

con = duckdb.connect()
con.execute(query)

n_products = con.execute(f"SELECT COUNT(*) FROM '{OUTPUT}'").fetchall()[0][0]
print(f"Products sold in France: {n_products:,}")
print(con.execute(f"""
    SELECT nova_group, COUNT(*) AS n_products
    FROM '{OUTPUT}' GROUP BY nova_group ORDER BY nova_group
""").df())