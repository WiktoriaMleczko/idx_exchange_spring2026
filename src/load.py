import pandas as pd
from pathlib import Path

## Week 1: Monthly Dataset Aggregation

# Define Folder Paths for  sold and listed CSV files
sold_path = Path("/Users/wiktoriamleczko/idx_exchange_spring2026/sold_all")
listed_path = Path("/Users/wiktoriamleczko/idx_exchange_spring2026/listed_all")

# Combines monthly listing and sold datasets (Jan 2024 → Mar 2026)
sold_files = sorted(sold_path.glob("*.csv"))
sold_all = pd.concat(
    [pd.read_csv(f, low_memory=False) for f in sold_files],
    ignore_index=True,
)
print("Total sold rows after concat:", len(sold_all))

listed_files = sorted(listed_path.glob("*.csv"))
listed_all = pd.concat(
    [pd.read_csv(f, low_memory=False) for f in listed_files],
    ignore_index=True,
)
print("Total listed rows after concat:", len(listed_all))

# Basic shape and column info
print("SOLD SHAPE:", sold_all.shape)
print("LISTED SHAPE:", listed_all.shape)
#SOLD SHAPE: (568183, 84)
#LISTED SHAPE: (814004, 84)

print("\nSOLD INFO:")
print(sold_all.info())

print("\nLISTED INFO:")
print(listed_all.info())

# Check property types
print("\nSold property types:")
print(sold_all["PropertyType"].value_counts(dropna=False))

print("\nListed property types:")
print(listed_all["PropertyType"].value_counts(dropna=False))

# Filter to Residential properties ONLY
sold_res = sold_all[sold_all["PropertyType"] == "Residential"].copy()
listed_res = listed_all[listed_all["PropertyType"] == "Residential"].copy()

print("Sold before:", len(sold_all))
print("Sold after Residential filter:", len(sold_res))
#Sold before: 568183
#Sold after Residential filter: 381849

print("Listed before:", len(listed_all))
print("Listed after Residential filter:", len(listed_res))
#Listed before: 814004
#Listed after Residential filter: 514651

# Save filtered datasets into CSVs
sold_res.to_csv("sold_residential.csv", index=False)
listed_res.to_csv("listed_residential.csv", index=False)
