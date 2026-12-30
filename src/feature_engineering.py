import numpy as np
import pandas as pd

## Week 5 & 6: Feature Engineering & Market Metrics

listed_clean = pd.read_csv("listed_clean.csv").copy()
sold_clean = pd.read_csv("sold_clean.csv").copy()

# Feature Engineering for Sold Dataset

# Price per Square Foot
sold_clean["PricePerSqFt"] = sold_clean["ClosePrice"] / sold_clean["LivingArea"]

# Price Close to Price Ratio
sold_clean["PriceRatio"] = sold_clean["ClosePrice"] / sold_clean["ListPrice"]

sold_clean[['PricePerSqFt', 'PriceRatio']].describe()

# Convert date columns to datetime and check their dtypes for confirmation
for col in ["CloseDate", "ListingContractDate", "PurchaseContractDate"]:
    sold_clean[col] = pd.to_datetime(sold_clean[col], errors="coerce")
    print(col, sold_clean[col].dtype)

# Time Features

# Time fields: year, month, and a year-month key from CloseDate
sold_clean["close_year"] = sold_clean["CloseDate"].dt.year
sold_clean["close_month"] = sold_clean["CloseDate"].dt.month
sold_clean["YearMonth"] = sold_clean["CloseDate"].dt.to_period("M").astype(str)

# Days on Market
sold_clean["days_to_close"] = (
    sold_clean["CloseDate"] - sold_clean["ListingContractDate"]
).dt.days

# Days it takes from listing to contract
sold_clean["contract_length_days"] = (
    sold_clean["PurchaseContractDate"] - sold_clean["ListingContractDate"]
).dt.days

# Invalid timeline check 
for df in [sold_clean]:
    df["invalid_listing_to_contract_flag"] = df["contract_length_days"] < 0
    df["invalid_contract_to_close_flag"] = df["days_to_close"] < 0
    print(df[["invalid_listing_to_contract_flag", "invalid_contract_to_close_flag"]].sum())

# These indicate purchase contract date occurred before the listing date or that a close date occurred before the purchase contract date, which is also invalid, which is not logically viable, therefore these values will be dropped.

# Drop invalid values 
before = len(sold_clean)
sold_clean = sold_clean[
    ~(sold_clean["invalid_listing_to_contract_flag"] | sold_clean["invalid_contract_to_close_flag"])
].copy()
print("Sold rows removed (invalid timeline):", before - len(sold_clean))
print("Sold rows remaining:", len(sold_clean))
#invalid_listing_to_contract_flag: 208
#invalid_contract_to_close_flag       44
#Sold rows removed (invalid timeline): 209
#Sold rows remaining: 348770

# Overall Median Price in California 
overall_median_price = sold_clean["ClosePrice"].median()
print(overall_median_price)
# 785000.0

# Do most homes in California sell above or below the overall median price?
sold_clean["PriceRatio"].mean()
# Since the mean is over 1, we can infer that most homes sell close to their listing price, but some properties sell above list price, indicating that there is a competitive market and demand.


# Fastest selling Areas 
sold_clean.groupby("CountyOrParish")["DaysOnMarket"].median().sort_values()
# Fastest selling counties are Sierra, Clark, and Colusa.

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
        # Average Price Ratio
        avg_price_ratio=("PriceRatio", "mean"),
        # Average Price Per Square Foot
        median_price_per_sqft=("PricePerSqFt", "median"),
        # Average Days on Market
        avg_days_on_market=("DaysOnMarket", "mean"),
        # Median Days on Market
        median_days_on_market=("DaysOnMarket", "median")
    )
    # Sort by most expensive counties
    .sort_values("median_close_price", ascending=False)
)


print(county_summary)
# Note. The most expensive county is San Mateo  with an average close price of  $1,378,000.

# Comparison by Property Type Level  (Only Residential)
property_type_summary = (sold_clean
    .groupby("PropertyType")
    .agg(
        # Total Amount of Sales
        total_sales=("ClosePrice", "count"),
        # Median Home Price
        median_close_price=("ClosePrice", "median"),
        # Average Home Price
        avg_close_price=("ClosePrice", "mean"),
        # Average Price Ratio
        avg_price_ratio=("PriceRatio", "mean"),
        # Average Price Per Square Foot
        median_price_per_sqft=("PricePerSqFt", "median"),
        # Average Days on Market
        avg_days_on_market=("DaysOnMarket", "mean"),
        # Median Days on Market
        median_days_on_market=("DaysOnMarket", "median")
    )
    # Sort by most expensive property types
    .sort_values("median_close_price", ascending=False)
)

print(property_type_summary)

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
)

print("\nTopListing offices:", listing_offices.head())
print("\nTop Agents:", agents.head())

# Save CSV Files
sold_clean.to_csv("sold_feature_engineered.csv", index=False)
listed_clean.to_csv("listed_feature_engineered.csv", index=False)

# Save tables to outputs folder
import os
os.makedirs("outputs", exist_ok=True)

county_summary.to_csv("outputs/county_summary.csv")
property_type_summary.to_csv("outputs/property_type_summary.csv")
listing_offices.to_csv("outputs/listing_office_summary.csv")
agents.to_csv("outputs/agents.csv")
