import pandas as pd
from pathlib import Path

## Week 1: Monthly Dataset Aggregation

# Create the data folder for saved outputs
Path("data").mkdir(exist_ok=True)

# Define Folder Paths for  sold and listed CSV files
sold_path = Path("/Users/wiktoriamleczko/idx_exchange_spring2026/sold_all")
listings_path = Path("/Users/wiktoriamleczko/idx_exchange_spring2026/listed_all")

# Combines monthly listing and sold datasets (Jan 2024 → Mar 2026)
sold_files = sorted(sold_path.glob("*.csv"))
sold_all = pd.concat(
    [pd.read_csv(f, low_memory=False) for f in sold_files],
    ignore_index=True,
)
print("Total sold rows after concat:", len(sold_all))

listings_files = sorted(listings_path.glob("*.csv"))
listings_all = pd.concat(
    [pd.read_csv(f, low_memory=False) for f in listings_files],
    ignore_index=True,
)
print("Total listing rows after concat:", len(listings_all))

# Basic shape and column info
print("SOLD SHAPE:", sold_all.shape)
print("LISTINGS SHAPE:", listings_all.shape)
#SOLD SHAPE: (568183, 84)
#LISTED SHAPE: (814004, 84)

print("\nSOLD INFO:")
sold_all.info()

print("\nLISTINGS INFO:")
listings_all.info()

# Check property types
print("\nSold property types:")
print(sold_all["PropertyType"].value_counts(dropna=False))

print("\nListing property types:")
print(listings_all["PropertyType"].value_counts(dropna=False))

# Filter to Residential properties ONLY
sold_raw = sold_all[sold_all["PropertyType"] == "Residential"].copy()
listings_raw = listings_all[listings_all["PropertyType"] == "Residential"].copy()

print("Sold before:", len(sold_all))
print("Sold after Residential filter:", len(sold_raw))
#Sold before: 568183
#Sold after Residential filter: 381849

print("Listings before:", len(listings_all))
print("Listings after Residential filter:", len(listings_raw))
#Listed before: 814004
#Listed after Residential filter: 514651

# Save filtered datasets into CSVs
sold_raw.to_csv("data/sold_raw.csv", index=False)
listings_raw.to_csv("data/listings_raw.csv", index=False)
