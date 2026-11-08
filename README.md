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

## Limitations

- The model is trained on NOVA-labeled products, which are better documented and more popular than the rest of the database. Performance may be lower on niche or poorly documented products.

- Fresh meat/fish and alcoholic beverages are under-represented in the labeled data (they often have no ingredient list), so predictions for these categories should be read with caution.

## Project structure

- `src/download.py`: downloads the raw data

- `src/explore.py`: prints the schema of the raw files

- `src/ingest.py`: extracts French products and the useful columns

- `src/audit.py`: data quality audit of labeled products

- `src/clean.py`: applies the cleaning rules

- `notebooks/01_eda.ipynb`: exploratory analysis and cleaning decisions

- `reports/`: generated reports (schema, audit, cleaning log)

- `data/`: raw and processed data (not versioned, rebuilt by the scripts)

## How to reproduce

```

pip install duckdb pandas pyarrow huggingface_hub

python src/[download.py](http://download.py)

python src/[ingest.py](http://ingest.py)

python src/[clean.py](http://clean.py)

```
