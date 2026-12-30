import pandas as pd
from pathlib import Path
from config import MIN_SALES_PER_COUNTY

## Week 5 & 6: Feature Engineering & Market Metrics

# Load the cleaned sold dataset saved in Week 4
sold_clean = pd.read_csv("data/sold_clean.csv", low_memory=False)

# Feature Engineering for Sold Dataset

# Price per Square Foot
sold_clean["PricePerSqFt"] = sold_clean["ClosePrice"] / sold_clean["LivingArea"]

# Price Close to Price Ratio
sold_clean["PriceRatio"] = sold_clean["ClosePrice"] / sold_clean["ListPrice"]

print(sold_clean[["PricePerSqFt", "PriceRatio"]].describe())

# Convert date columns to datetime and check their dtypes for confirmation
for col in ["CloseDate", "ListingContractDate", "PurchaseContractDate"]:
    sold_clean[col] = pd.to_datetime(sold_clean[col], errors="coerce")
    print(col, sold_clean[col].dtype)

# Time Features

# Time fields: year, month, and a year-month key from CloseDate
sold_clean["close_year"] = sold_clean["CloseDate"].dt.year
sold_clean["close_month"] = sold_clean["CloseDate"].dt.month
sold_clean["YearMonth"] = sold_clean["CloseDate"].dt.to_period("M")

# Days from listing to close
sold_clean["days_to_close"] = (
    sold_clean["CloseDate"] - sold_clean["ListingContractDate"]
).dt.days

# Days it takes from listing to contract
sold_clean["contract_length_days"] = (
    sold_clean["PurchaseContractDate"] - sold_clean["ListingContractDate"]
).dt.days

# Days from purchase contract to close (negative means closed before the contract)
sold_clean["contract_to_close_days"] = (
    sold_clean["CloseDate"] - sold_clean["PurchaseContractDate"]
).dt.days

# Invalid timeline check
sold_clean["invalid_listing_to_contract_flag"] = sold_clean["contract_length_days"] < 0
sold_clean["invalid_contract_to_close_flag"] = sold_clean["contract_to_close_days"] < 0
print(sold_clean[["invalid_listing_to_contract_flag",
                  "invalid_contract_to_close_flag"]].sum())

# These indicate the purchase contract happened before the listing, or the close happened before the purchase contract, which is not logically viable, so these rows are dropped.

before = len(sold_clean)
sold_clean = sold_clean[
    ~(sold_clean["invalid_listing_to_contract_flag"] |
      sold_clean["invalid_contract_to_close_flag"])
].copy()
print("Sold rows removed (invalid timeline):", before - len(sold_clean))
print("Sold rows remaining:", len(sold_clean))

# Overall Median Price in California
overall_median_price = sold_clean["ClosePrice"].median()
print("Overall median close price:", overall_median_price)

# Do most homes in California sell above or below list price?
# The median is used because a few extreme sales can pull the mean above 1.
print("Median sale-to-list ratio:", sold_clean["PriceRatio"].median())
print("Share sold above list price:", (sold_clean["PriceRatio"] > 1).mean())

# County Level Comparison
county_summary = (
    sold_clean
    .groupby("CountyOrParish")
    .agg(
        # Total Amount of Sales
        total_sales=("ClosePrice", "count"),
        # Median Home Price
        median_close_price=("ClosePrice", "median"),
        # Average Home Price
        avg_close_price=("ClosePrice", "mean"),
        # Median Price Ratio
        median_price_ratio=("PriceRatio", "median"),
        # Median Price Per Square Foot
        median_price_per_sqft=("PricePerSqFt", "median"),
        # Average Days on Market
        avg_days_on_market=("DaysOnMarket", "mean"),
        # Median Days on Market
        median_days_on_market=("DaysOnMarket", "median")
    )
)

# Keep only counties with enough sales to be reliable
county_summary = county_summary[county_summary["total_sales"] >= MIN_SALES_PER_COUNTY]

# Sort by most expensive counties
county_summary = county_summary.sort_values("median_close_price", ascending=False)
print(county_summary)

# Fastest selling counties (lowest median days on market)
print(county_summary.sort_values("median_days_on_market").head(5))

# Top Listing Offices
listing_offices = (
    sold_clean
    .groupby("ListOfficeName")
    .agg(
        sold_units=("ClosePrice", "count"),
        total_sales_volume=("ClosePrice", "sum"),
        median_close_price=("ClosePrice", "median"),
        avg_days_on_market=("DaysOnMarket", "mean")
    )
    .sort_values("total_sales_volume", ascending=False)
    .head(20)
)

# Top Agents
agents = (
    sold_clean
    .groupby("ListAgentFullName")
    .agg(
        sold_units=("ClosePrice", "count"),
        total_sales_volume=("ClosePrice", "sum"),
        median_close_price=("ClosePrice", "median")
    )
    .sort_values("total_sales_volume", ascending=False)
    .head(20)
)

print("\nTop listing offices:")
print(listing_offices.head())
print("\nTop agents:")
print(agents.head())

# Save the feature-engineered sold dataset
Path("data").mkdir(exist_ok=True)
sold_clean.to_csv("data/sold_features.csv", index=False)

# Save tables to outputs folder
Path("outputs").mkdir(exist_ok=True)
county_summary.to_csv("outputs/county_summary.csv")
listing_offices.to_csv("outputs/listing_office_summary.csv")
agents.to_csv("outputs/agents.csv")
