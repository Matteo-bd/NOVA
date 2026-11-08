"""Download raw data from Hugging Face (Open Food Facts and Open Prices)."""
from huggingface_hub import hf_hub_download

# Open Food Facts product database (~8 GB)
hf_hub_download("openfoodfacts/product-database", "food.parquet",
                repo_type="dataset", local_dir="data/raw")

# Open Prices
hf_hub_download("openfoodfacts/open-prices", "prices.parquet",
                repo_type="dataset", local_dir="data/raw")

print("Download complete")