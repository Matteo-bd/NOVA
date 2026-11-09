# NOVA Basket

**How far can we trust nutrient-based predictions of food processing, and how can they help improve an open food database?**

## Context

The NOVA classification ranks foods from 1 (unprocessed) to 4 (ultra-processed). Open Food Facts computes it from the ingredient list, but 93% of the clean French products without a NOVA group (~473k) have nutrition facts and no recognized ingredients: their processing level is unknown.

## Related work

- Menichetti et al. (2023, *Nature Communications*) showed with FoodProX that nutrient concentrations predict NOVA on US data.
- Arora et al. (2025, arXiv) applied the same idea to the global Open Food Facts database and report ~85% accuracy with 7–8 nutrients, using random stratified cross-validation.

## What this project adds

1. **Stricter evaluation**: grouped split by product (same name and brand) to prevent leakage between pack sizes, macro F1 and per-class errors instead of accuracy alone.
2. **Trust in the predictions**: probability calibration, label noise analysis, and selection bias between labeled and unlabeled products.
3. **Decisions**: a prioritized list of products for Open Food Facts contributors to complete, and a data quality report of suspicious entries.
4. **Focus on France**: nutrients + food category, analysis by brand and retailer.

## Data

- **Open Food Facts** product database (Parquet export from Hugging Face), filtered to products sold in France.
- **Open Prices** (to be added later).

|                         | Products  | Share |
| ----------------------- | --------- | ----- |
| Products sold in France | 1,295,306 | 100%  |
| with a NOVA group       | 343,991   | 27%   |
| without a NOVA group    | 951,315   | 73%   |

NOVA distribution among labeled products:

| NOVA | Meaning                            | Products | Share |
| ---- | ---------------------------------- | -------- | ----- |
| 1    | Unprocessed or minimally processed | 45,402   | 13%   |
| 2    | Processed culinary ingredients     | 27,786   | 8%    |
| 3    | Processed foods                    | 73,409   | 21%   |
| 4    | Ultra-processed foods              | 197,394  | 57%   |

Classes are imbalanced (NOVA 4 is the majority), so models are evaluated with macro F1 rather than accuracy.

## Data cleaning

Rules were defined from a data quality audit (`notebooks/01_eda.ipynb`) and applied by `src/clean.py`:

| Step                              | Products    |
| --------------------------------- | ----------- |
| Products sold in France           | 1,295,306   |
| − obsolete or duplicated barcodes | 28          |
| − missing mandatory nutrients     | 462,403     |
| − physically impossible values    | 6,199       |
| − inconsistent energy             | 22,333      |
| **= clean products**              | **804,343** |
| of which with a NOVA group        | 296,806     |

Fiber is not mandatory on EU labels: it is kept when available, with a `fiber_missing` flag.

## Feature engineering

Features are built by `src/features.py` and checked by `src/check_features.py` (`reports/features_check.txt`).

**Food category.** A hybrid category (43 values) uses the Open Food Facts sub-group when it has at least 500 products, and the main food group (12 values) otherwise. Beverage sub-groups that encode an ingredient (sweetened, artificially sweetened, unsweetened) are collapsed into "beverages", since NOVA is computed from ingredients.

**Energy shares are computed from macronutrients, not from declared energy.** The shares of energy from fat, carbohydrates and protein are divided by macronutrient energy (9 × fat + 4 × carbohydrates + 4 × protein). A first version divided by declared energy: 13,754 products (1.7%) had shares summing to more than 120%, mainly because of rounding on near-zero energies, polyols in sugar-free confectionery, labeling tolerances and a few data entry errors. Shares now always lie in [0, 1] and sum to 100%. No product was removed.

**Energy gap.** `energy_gap` = (declared energy − macronutrient energy) / macronutrient energy, left empty when macronutrient energy is below 10 kcal. It is positive for alcohol and fiber, negative for polyols, and its extreme values flag suspicious entries for the data quality report.

**Other features.** Ratios between nutrients, a `no_salt` flag and the `fiber_missing` flag.

**Product groups.** `group_id` combines the normalized product name and first brand (lowercase, accents and punctuation removed). Records whose name or brand is empty after normalization fall back to their barcode. This gives 735,272 groups; 8.6% of records share their group with at least one other record. Groups are used for the train/test split, so that variants of the same product never appear on both sides.

## Label quality

NOVA labels in Open Food Facts are computed from ingredient lists, which can be incomplete or badly OCR'd. To measure how much this matters, products were grouped by normalized name and brand (`group_id`), and groups whose labeled records disagree were inspected.

- 9.8% of multi-record groups disagree on NOVA, but a manual check of 40 stratified groups shows that most conflicts (60%) are genuine product variants.
- Estimated visible label noise: **about 1% of records in multi-record groups** (95% bootstrap interval 0.5–1.5%), weighted by conflict type. This is a lower bound: isolated records (85% of labeled products) cannot be checked this way.
- Errors mostly lower NOVA (10 of 12): missing ingredients hide the markers of ultra-processing.
- OFF assigns NOVA 2 from the category when ingredients are missing, so category-based models are compared with nutrient-only models on that class to detect circularity.

Details: `notebooks/02_label_noise.ipynb`, `reports/label_check_verdicts.csv`.

## Limitations

- The model is trained on NOVA-labeled products, which are better documented and more popular than the rest of the database. Performance may be lower on niche or poorly documented products.
- Fresh meat/fish and alcoholic beverages are under-represented in the labeled data (they often have no ingredient list), so predictions for these categories should be read with caution.
- Products without a name or brand cannot be grouped (their `group_id` is their barcode), so a few variants of the same product may still fall on both sides of the split.
- Sweeteners are invisible in nutrition facts: a diet soda and a bottle of water have the same nutrients but different NOVA groups.

## Project structure

- `src/download.py`: downloads the raw data
- `src/explore.py`: prints the schema of the raw files
- `src/ingest.py`: extracts French products and the useful columns
- `src/audit.py`: data quality audit of labeled products
- `src/clean.py`: applies the cleaning rules
- `src/features.py`: builds the features and `group_id`
- `src/check_features.py`: checks feature ranges and labeled products by category
- `notebooks/01_eda.ipynb`: exploratory analysis and cleaning decisions
- `notebooks/02_label_noise.ipynb`: label conflicts, manual check and noise estimate
- `docs/evaluation_protocol.md`: evaluation protocol, written before any model training
- `reports/`: generated reports (schema, audit, cleaning log, feature checks, label check sample and verdicts)
- `data/`: raw and processed data (not versioned, rebuilt by the scripts)

## How to reproduce

```
pip install duckdb pandas pyarrow huggingface_hub
python src/download.py
python src/ingest.py
python src/clean.py
python src/features.py
python src/check_features.py

```

# NOVA Basket

**How far can we trust nutrient-based predictions of food processing, and how can they help improve an open food database?**

## Context

The NOVA classification ranks foods from 1 (unprocessed) to 4 (ultra-processed). Open Food Facts computes it from the ingredient list, but 93% of the clean French products without a NOVA group (~473k) have nutrition facts and no recognized ingredients: their processing level is unknown.

## Related work

- Menichetti et al. (2023, *Nature Communications*) showed with FoodProX that nutrient concentrations predict NOVA on US data.

- Arora et al. (2025, arXiv) applied the same idea to the global Open Food Facts database and report ~85% accuracy with 7–8 nutrients, using random stratified cross-validation.

## What this project adds

1. **Stricter evaluation**: grouped split by product (same name and brand) to prevent leakage between pack sizes, macro F1 and per-class errors instead of accuracy alone.

2. **Trust in the predictions**: probability calibration, label noise analysis, and selection bias between labeled and unlabeled products.

3. **Decisions**: a prioritized list of products for Open Food Facts contributors to complete, and a data quality report of suspicious entries.

4. **Focus on France**: nutrients + food category, analysis by brand and retailer.

## Data

- **Open Food Facts** product database (Parquet export from Hugging Face), filtered to products sold in France.

- **Open Prices** (to be added later).

| | Products | Share |

|---|---|---|

| Products sold in France | 1,295,306 | 100% |

| with a NOVA group | 343,991 | 27% |

| without a NOVA group | 951,315 | 73% |

NOVA distribution among labeled products:

| NOVA | Meaning | Products | Share |

|---|---|---|---|

| 1 | Unprocessed or minimally processed | 45,402 | 13% |

| 2 | Processed culinary ingredients | 27,786 | 8% |

| 3 | Processed foods | 73,409 | 21% |

| 4 | Ultra-processed foods | 197,394 | 57% |

Classes are imbalanced (NOVA 4 is the majority), so models are evaluated with macro F1 rather than accuracy.

## Data cleaning

Rules were defined from a data quality audit `notebooks/01_eda.ipynb`) and applied by `src/clean.py`:

| Step | Products |

|---|---|

| Products sold in France | 1,295,306 |

| − obsolete or duplicated barcodes | 28 |

| − missing mandatory nutrients | 462,403 |

| − physically impossible values | 6,199 |

| − inconsistent energy | 22,333 |

| **= clean products** | **804,343** |

| of which with a NOVA group | 296,806 |

Fiber is not mandatory on EU labels: it is kept when available, with a `fiber_missing` flag.

## Feature engineering

Features are built by `src/features.py` and checked by `src/check_features.py` `reports/features_check.txt`).

**Food category.** A hybrid category (43 values) uses the Open Food Facts sub-group when it has at least 500 products, and the main food group (12 values) otherwise. Beverage sub-groups that encode an ingredient (sweetened, artificially sweetened, unsweetened) are collapsed into "beverages", since NOVA is computed from ingredients.

**Energy shares are computed from macronutrients, not from declared energy.** The shares of energy from fat, carbohydrates and protein are divided by macronutrient energy (9 × fat + 4 × carbohydrates + 4 × protein). A first version divided by declared energy: 13,754 products (1.7%) had shares summing to more than 120%, mainly because of rounding on near-zero energies, polyols in sugar-free confectionery, labeling tolerances and a few data entry errors. Shares now always lie in [0, 1] and sum to 100%. No product was removed.

**Energy gap.** `energy_gap` = (declared energy − macronutrient energy) / macronutrient energy, left empty when macronutrient energy is below 10 kcal. It is positive for alcohol and fiber, negative for polyols, and its extreme values flag suspicious entries for the data quality report.

**Other features.** Ratios between nutrients, a `no_salt` flag and the `fiber_missing` flag.

**Product groups.** `group_id` combines the normalized product name and first brand (lowercase, accents and punctuation removed). Records whose name or brand is empty after normalization fall back to their barcode. This gives 735,272 groups; 8.6% of records share their group with at least one other record. Groups are used for the train/test split, so that variants of the same product never appear on both sides.

## Label quality

NOVA labels in Open Food Facts are computed from ingredient lists, which can be incomplete or badly OCR'd. To measure how much this matters, products were grouped by normalized name and brand `group_id`), and groups whose labeled records disagree were inspected.

- 9.8% of multi-record groups disagree on NOVA, but a manual check of 40 stratified groups shows that most conflicts (60%) are genuine product variants.

- Estimated visible label noise: **about 1% of records in multi-record groups** (95% bootstrap interval 0.5–1.5%), weighted by conflict type. This is a lower bound: isolated records (85% of labeled products) cannot be checked this way.

- Errors mostly lower NOVA (10 of 12): missing ingredients hide the markers of ultra-processing.

- OFF assigns NOVA 2 from the category when ingredients are missing, so category-based models are compared with nutrient-only models on that class to detect circularity.

Details: `notebooks/02_label_noise.ipynb`, `reports/label_check_verdicts.csv`.

## Limitations

- The model is trained on NOVA-labeled products, which are better documented and more popular than the rest of the database. Performance may be lower on niche or poorly documented products.

- Fresh meat/fish and alcoholic beverages are under-represented in the labeled data (they often have no ingredient list), so predictions for these categories should be read with caution.

- Products without a name or brand cannot be grouped (their `group_id` is their barcode), so a few variants of the same product may still fall on both sides of the split.

- Sweeteners are invisible in nutrition facts: a diet soda and a bottle of water have the same nutrients but different NOVA groups.

## Project structure

- `src/download.py`: downloads the raw data

- `src/explore.py`: prints the schema of the raw files

- `src/ingest.py`: extracts French products and the useful columns

- `src/audit.py`: data quality audit of labeled products

- `src/clean.py`: applies the cleaning rules

- `src/features.py`: builds the features and `group_id`

- `src/check_features.py`: checks feature ranges and labeled products by category

- `notebooks/01_eda.ipynb`: exploratory analysis and cleaning decisions

- `notebooks/02_label_noise.ipynb`: label conflicts, manual check and noise estimate

- `docs/evaluation_protocol.md`: evaluation protocol, written before any model training

- `reports/`: generated reports (schema, audit, cleaning log, feature checks, label check sample and verdicts)

- `data/`: raw and processed data (not versioned, rebuilt by the scripts)

## How to reproduce

```

pip install duckdb pandas pyarrow huggingface_hub

python src/[download.py](http://download.py)

python src/[ingest.py](http://ingest.py)

python src/[clean.py](http://clean.py)

python src/[features.py](http://features.py)

python src/check_[features.py](http://features.py)

```
