"""Download the Open Food Facts product database (Parquet export) from Hugging Face.

The dataset is updated several times a day, so the revision is pinned to the
snapshot used in this project: every result can be reproduced from it.
"""
from huggingface_hub import hf_hub_download

REVISION = "92cf2f1cbf3c51b8929f138105991ef1c4e72aa3"  # published on 2026-11-07

# Open Food Facts product database (about 8 GB), saved to data/raw/food.parquet
hf_hub_download(
    "openfoodfacts/product-database",
    "food.parquet",
    repo_type="dataset",
    revision=REVISION,
    local_dir="data/raw",
)

print(f"Download complete: data/raw/food.parquet (revision {REVISION[:7]})")