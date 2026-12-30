import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

## Week 2 & 3: EDA Analysis 

# Load the Residential datasets saved in Week 1
sold_raw = pd.read_csv("data/sold_raw.csv", low_memory=False)
listings_raw = pd.read_csv("data/listings_raw.csv", low_memory=False)

# CSV Inspection
print("Sold shape:", sold_raw.shape)
print("Listings shape:", listings_raw.shape)

print("Sold columns:", sold_raw.columns)
print("Listing columns:", listings_raw.columns)

print("Sold datatypes:", sold_raw.dtypes)
print("Listing datatypes:", listings_raw.dtypes)

# Missing Values Summary for Sold
missing_sold = sold_raw.isnull().sum()
missing_sold_percent = (missing_sold / len(sold_raw)) * 100

missing_sold_df = pd.DataFrame({
    "missing_count": missing_sold,
    "missing_percent": missing_sold_percent
})

print(missing_sold_df.sort_values(by="missing_percent", ascending=False).head(20))

# Missing Values Summary for Listing
missing_listings = listings_raw.isnull().sum()
missing_listings_percent = (missing_listings / len(listings_raw)) * 100

missing_listings_df = pd.DataFrame({
    "missing_count": missing_listings,
    "missing_percent": missing_listings_percent
})

print(missing_listings_df.sort_values(by="missing_percent", ascending=False).head(20))

# Flag columns above 90% missing
print("Sold columns > 90% missing:")
print(missing_sold_df[missing_sold_df["missing_percent"] > 90])

print("Listings columns > 90% missing:")
print(missing_listings_df[missing_listings_df["missing_percent"] > 90])


# Creating the Numeric Summary
numeric_cols = [
    "ClosePrice", "ListPrice", "OriginalListPrice",
    "LivingArea", "LotSizeAcres",
    "BedroomsTotal", "BathroomsTotalInteger",
    "DaysOnMarket", "YearBuilt"
]

for col in numeric_cols:
    print(f"\n===== {col} =====")
    # Drop null values
    data = sold_raw[col].dropna()

    # Summary stats 
    print(data.describe())
    print("Percentiles:")
    print(data.quantile([0.01, 0.25, 0.5, 0.75, 0.99]))

    upper = data.quantile(0.99)
    capped = data[data <= upper]

    # Histogram (cap at 99th percentile because much of the data is very high)
    plt.figure()
    capped.hist(bins=50)
    plt.title(f"{col} (up to 99th percentile)")
    plt.show()

    # Boxplot (cap at 99th percentile because much of the data is very high)
    plt.figure()
    capped.plot.box()
    plt.title(f"Boxplot of {col} (up to 99th percentile)")
    plt.ylabel(col)
    plt.show()

# Looking at the the following price variables: ClosePrice, ListPrice, and OriginalListPrice, all three distributions are heavily right-skewed. 
# Most properties are concentrated around 1M and there is a long right tail extending to multi-million properties. 
# Since the shapes share very similar patterns across all three variables, we can determine that most homes are in a typical range and a small number of luxury properties is what is pulling the data upwards and acting as outliers.
# More specifcially:
## LivingArea column right-skewed, homes fall between 1000 to 2500 sqft, with a decline as properties are larger.
## LotSizeAcres is skewed toward 0
