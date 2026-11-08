# NOVA Basket

Can we predict how processed a food product is (NOVA group) from its nutrition facts alone, and use it to build a less processed grocery basket at constant budget?

## Data

- **Open Food Facts** product database (Parquet export from Hugging Face), filtered to products sold in France.

- **Open Prices** (to be added for the basket optimization step).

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

## Project structure

- `src/download.py`: downloads the raw data

- `src/explore.py`: prints the schema of the raw files

- `src/ingest.py`: extracts French products and the useful columns

- `data/`: raw and processed data (not versioned, rebuilt by the scripts)

## How to reproduce

```

pip install duckdb pandas pyarrow huggingface_hub

python src/[download.py](http://download.py)

python src/[ingest.py](http://ingest.py)

```