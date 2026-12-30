# All imports for data processing, visualization, and file handling
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from config import MIN_SALES_PER_COUNTY
import seaborn as sns 
from scipy.stats import spearmanr
from pathlib import Path
import matplotlib.dates as mdates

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

## Mortgage Rate Join (FRED)

# Load the Residential datasets saved in Week 1
sold_raw = pd.read_csv("data/sold_raw.csv", low_memory=False)
listings_raw = pd.read_csv("data/listings_raw.csv", low_memory=False)

# Download mortgage rate series from FRED
url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US"
mortgage = pd.read_csv(url)

print(mortgage.head())
print(mortgage.columns)

# Renaming columns 
mortgage = mortgage.rename(columns={
    "observation_date": "date",
    "MORTGAGE30US": "rate_30yr_fixed"
})

# Converting to datetimes
mortgage["date"] = pd.to_datetime(mortgage["date"], errors="coerce")

# FRED uses "." for missing values, which loads as text, so convert to numbers
mortgage["rate_30yr_fixed"] = pd.to_numeric(mortgage["rate_30yr_fixed"], errors="coerce")

# Resample weekly rates to monthly averages
mortgage["YearMonth"] = mortgage["date"].dt.to_period("M")

mortgage_monthly = (
    mortgage.groupby("YearMonth")["rate_30yr_fixed"]
    .mean()
    .reset_index()
)

# Create a matching YearMonth key on the MLS datasets
# Sold records use the close month and listed records use the listing month
sold_raw["CloseDate"] = pd.to_datetime(sold_raw["CloseDate"], errors="coerce")
listings_raw["ListingContractDate"] = pd.to_datetime(listings_raw["ListingContractDate"], errors="coerce")

sold_raw["YearMonth"] = sold_raw["CloseDate"].dt.to_period("M")
listings_raw["YearMonth"] = listings_raw["ListingContractDate"].dt.to_period("M")

# Left-join the monthly rate onto each dataset
sold_with_rates = sold_raw.merge(mortgage_monthly, on="YearMonth", how="left")
listings_with_rates = listings_raw.merge(mortgage_monthly, on="YearMonth", how="left")

# Merge Validation
print("Sold rows without a rate:", sold_with_rates["rate_30yr_fixed"].isnull().sum())
print("Listings rows without a rate:", listings_with_rates["rate_30yr_fixed"].isnull().sum())

# Save CSV files
sold_with_rates.to_csv("data/sold_with_rates.csv", index=False)
listings_with_rates.to_csv("data/listings_with_rates.csv", index=False)

### Week 4: Data Cleaning

# Load the rate-joined datasets saved by the mortgage join step
sold_with_rates = pd.read_csv("data/sold_with_rates.csv", low_memory=False)
listings_with_rates = pd.read_csv("data/listings_with_rates.csv", low_memory=False)

# Create local copies for cleaning
sold_clean = sold_with_rates.copy()
listings_clean = listings_with_rates.copy()

print("Sold rows before cleaning:", len(sold_clean))
print("Listings rows before cleaning:", len(listings_clean))
# Sold rows before cleaning: 381849
# Listings rows before cleaning: 514651

# Convert date columns to datetime and summarize missing values
date_cols = [
    "CloseDate",
    "PurchaseContractDate",
    "ListingContractDate",
    "ContractStatusChangeDate"
]

for name, df in [("sold", sold_clean), ("listings", listings_clean)]:
    cols = [c for c in date_cols if c in df.columns]
    df[cols] = df[cols].apply(pd.to_datetime, errors="coerce")

    print(f"\nDate Consistency Summary for {name}:")
    for col in cols:
        na = df[col].isna()
        print(f"{col}: {df[col].dtype}, missing = {na.sum()} ({na.mean():.2%})")

## Quick Notes:
# Sold Dataset: Only approximately 0.15% of values in the ContractStatusChangeDate are missing and 0.05% in PurchaseContractDate.
# Due to the minimal proprotion these will not be removed.
# Listing Dataset: A significant portion of CloseDate (68.4%) and PurchaseContractDate (49.88%) are missing.
# However, these are listed propeties, and are not expected to have closed, essentially these columns are not necessary for listed property analysis.

# Convert all numeric columns to numeric types
numeric_cols = [
    'ClosePrice', 'ListPrice', 'OriginalListPrice',
    'LivingArea', 'LotSizeAcres',
    'BedroomsTotal', 'BathroomsTotalInteger',
    'DaysOnMarket', 'Latitude', 'Longitude'
]

for df in (sold_clean, listings_clean):
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove duplicate columns
dup_cols_sold = [col for col in sold_clean.columns if col.endswith(".1")]
sold_clean = sold_clean.drop(columns=dup_cols_sold)

dup_cols_listings = [col for col in listings_clean.columns if col.endswith(".1")]
listings_clean = listings_clean.drop(columns=dup_cols_listings)

# Drop sold rows missing the key dates
sold_clean = sold_clean[
    sold_clean["CloseDate"].notna() &
    sold_clean["ListingContractDate"].notna()
].copy()

# Remove invalid data
# Sold Dataset Cleaning
sold_before_rows = len(sold_clean)

sold_clean = sold_clean[
    (sold_clean['ClosePrice'] > 0) &
    (sold_clean['LivingArea'] > 0) &
    (sold_clean['DaysOnMarket'] >= 0) &
    (sold_clean['BedroomsTotal'] >= 0) &
    (sold_clean['BathroomsTotalInteger'] >= 0)
].copy()

sold_after_rows = len(sold_clean)

print("Rows before:", sold_before_rows)
print("Rows after:", sold_after_rows)
print("Rows removed:", sold_before_rows - sold_after_rows)

# Listings Dataset Cleaning
listings_before_rows = len(listings_clean)

listings_clean = listings_clean[
    (listings_clean['ListPrice'] > 0) &
    (listings_clean['LivingArea'] > 0) &
    (listings_clean['DaysOnMarket'] >= 0) &
    (listings_clean['BedroomsTotal'] >= 0) &
    (listings_clean['BathroomsTotalInteger'] >= 0)
].copy()
listings_after_rows = len(listings_clean)

print("Rows before:", listings_before_rows)
print("Rows after:", listings_after_rows)
print("Rows removed:", listings_before_rows - listings_after_rows)


# Flag invalid date consistencies (in CloseDate and ListingContractDate)
# ListingContractDate <= PurchaseContractDate <= CloseDate

sold_clean["listing_after_close_flag"] = (
    sold_clean["ListingContractDate"].notna() &
    sold_clean["CloseDate"].notna() &
    (sold_clean["ListingContractDate"] > sold_clean["CloseDate"])
)

sold_clean["purchase_after_close_flag"] = (
    sold_clean["PurchaseContractDate"].notna() &
    sold_clean["CloseDate"].notna() &
    (sold_clean["PurchaseContractDate"] > sold_clean["CloseDate"])
)

sold_clean["negative_timeline_flag"] = (
    sold_clean["ListingContractDate"].notna() &
    sold_clean["PurchaseContractDate"].notna() &
    (sold_clean["ListingContractDate"] > sold_clean["PurchaseContractDate"])
)
print(sold_clean[['listing_after_close_flag',
                  'purchase_after_close_flag',
                  'negative_timeline_flag']].sum())
#listing_after_close_flag: 56
#purchase_after_close_flag: 240
#negative_timeline_flag: 247

# Remove rows with invalid date inconsistencies
sold_clean = sold_clean[
    ~(sold_clean["listing_after_close_flag"] |
      sold_clean["purchase_after_close_flag"] |
      sold_clean["negative_timeline_flag"])
].copy()

# Since a listing may not have a CloseDate yet, just flag inconsistencies
listings_clean["listing_after_close_flag"] = (
    listings_clean["ListingContractDate"].notna() &
    listings_clean["CloseDate"].notna() &
    (listings_clean["ListingContractDate"] > listings_clean["CloseDate"])
)

listings_clean["purchase_after_close_flag"] = (
    listings_clean["PurchaseContractDate"].notna() &
    listings_clean["CloseDate"].notna() &
    (listings_clean["PurchaseContractDate"] > listings_clean["CloseDate"])
)

listings_clean["negative_timeline_flag"] = (
    listings_clean["ListingContractDate"].notna() &
    listings_clean["PurchaseContractDate"].notna() &
    (listings_clean["ListingContractDate"] > listings_clean["PurchaseContractDate"])
)

print(listings_clean[['listing_after_close_flag',
                      'purchase_after_close_flag',
                      'negative_timeline_flag']].sum())
# listing_after_close_flag: 69
# purchase_after_close_flag: 264
# negative_timeline_flag: 258


# Do a coordinate check, drop bad sold rows, flag listing rows with issues
for df in (sold_clean, listings_clean):
    df['missing_coord_flag'] = df['Latitude'].isna() | df['Longitude'].isna()
    df['zero_coord_flag'] = (df['Latitude'] == 0) | (df['Longitude'] == 0)
    df['invalid_longitude_flag'] = df['Longitude'] > 0
    df['implausible_coord_flag'] = (
        (df['Latitude'] < 32) | (df['Latitude'] > 42) |
        (df['Longitude'] < -125) | (df['Longitude'] > -114)
    )

print(sold_clean[['missing_coord_flag',
                  'zero_coord_flag',
                  'invalid_longitude_flag',
                  'implausible_coord_flag']].sum())
# missing_coord_flag: 15821
# zero_coord_flag: 25
# invalid_longitude_flag: 29
# implausible_coord_flag: 81

# Remove sold rows with invalid coordinates
sold_clean = sold_clean[
    ~(sold_clean["missing_coord_flag"] |
      sold_clean["zero_coord_flag"] |
      sold_clean["invalid_longitude_flag"] |
      sold_clean["implausible_coord_flag"])
].copy()

print("Final sold rows:", len(sold_clean))
print("Final listings rows:", len(listings_clean))

# Save cleaned datasets
sold_clean.to_csv("data/sold_clean.csv", index=False)
listings_clean.to_csv("data/listings_clean.csv", index=False)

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

## Week 7: Outlier Detection and Data Quality

# Load the feature-engineered sold data and the cleaned listings
sold_features = pd.read_csv("data/sold_features.csv", low_memory=False)
listings_clean = pd.read_csv("data/listings_clean.csv", low_memory=False)

# Dataset shape before outlier removal
print("Sold dataset shape before outlier removal:", sold_features.shape)
print("Listings dataset shape before outlier removal:", listings_clean.shape)

# Focus on key numerical columns: Price, Size, and Market Speed
key_cols = ['ClosePrice', 'LivingArea', 'DaysOnMarket']
# Listings have no close price yet, so they use ListPrice instead
listing_key_cols = ['ListPrice', 'LivingArea', 'DaysOnMarket']

print(sold_features[key_cols].describe())

# Function to identify outliers using the IQR method for any column
def iqr_outlier_flag(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Boolean to flag outliers
    flag = (df[col] < lower_bound) | (df[col] > upper_bound)
    return flag, lower_bound, upper_bound

# Apply IQR function to sold key columns and build a combined flag
sold_features["any_iqr_outlier_flag"] = False
for col in key_cols:
    flag, lower, upper = iqr_outlier_flag(sold_features, col)
    print(f"Outliers detected in column '{col}': {flag.sum():,}")
    print(f"Lower bound: {lower}, Upper bound: {upper}\n")
    sold_features["any_iqr_outlier_flag"] |= flag

# Apply IQR function to listing key columns and build a combined flag
listings_clean["any_iqr_outlier_flag"] = False
for col in listing_key_cols:
    flag, lower, upper = iqr_outlier_flag(listings_clean, col)
    print(f"Outliers detected in column '{col}': {flag.sum():,}")
    print(f"Lower bound: {lower}, Upper bound: {upper}\n")
    listings_clean["any_iqr_outlier_flag"] |= flag

print("Sold rows flagged as outliers:", sold_features["any_iqr_outlier_flag"].sum())
print("Listings rows flagged as outliers:", listings_clean["any_iqr_outlier_flag"].sum())

# Create clean filtered datasets
sold_filtered = sold_features[~sold_features["any_iqr_outlier_flag"]].copy()
listings_filtered = listings_clean[~listings_clean["any_iqr_outlier_flag"]].copy()

print("Sold Original:", len(sold_features))
print("Sold Filtered:", len(sold_filtered))
print("Listings Original:", len(listings_clean))
print("Listings Filtered:", len(listings_filtered))

# Median comparison: impact of outliers
median_compare_sold = pd.DataFrame({
    "before_filtering": sold_features[key_cols].median(),
    "after_filtering": sold_filtered[key_cols].median(),
})
median_compare_listings = pd.DataFrame({
    "before_filtering": listings_clean[listing_key_cols].median(),
    "after_filtering": listings_filtered[listing_key_cols].median(),
})

print("Sold Median")
print(median_compare_sold)
print("\nListings Median")
print(median_compare_listings)

# Making histograms for price before and after filtering
PLOT_DIR = Path("outputs/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plot_sets = {
    "sold": (sold_features, sold_filtered, "ClosePrice"),
    "listings": (listings_clean, listings_filtered, "ListPrice"),
}

for name, (before, after, price_col) in plot_sets.items():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    before[price_col].hist(bins=50, ax=axes[0])
    axes[0].set_title(f"{name.title()} Original {price_col} Distribution")
    axes[0].set_xlabel(price_col)

    after[price_col].hist(bins=50, ax=axes[1])
    axes[1].set_title(f"{name.title()} Filtered {price_col} Distribution")
    axes[1].set_xlabel(price_col)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{name}_{price_col}_before_after.png", dpi=150)
    plt.show()
    plt.close(fig)
    print(f"Saved {PLOT_DIR / f'{name}_{price_col}_before_after.png'}")

# Comparing the spread difference
print("\nSold spread comparison")
print(pd.DataFrame({
    "mean_before": sold_features[key_cols].mean(),
    "mean_after": sold_filtered[key_cols].mean(),
    "std_before": sold_features[key_cols].std(),
    "std_after": sold_filtered[key_cols].std(),
}))

# Save outlier-filtered datasets
sold_filtered.to_csv("data/sold_filtered.csv", index=False)
listings_filtered.to_csv("data/listings_filtered.csv", index=False)

## Week 8: Data Visualizations (adjusted for outliers)
sold = pd.read_csv("data/sold_filtered.csv", low_memory=False)
listed = pd.read_csv("data/listings_filtered.csv", low_memory=False)

# Market Trends 
# Monthly Median Close Price (3-month (seasonal) rolling average)
# For readability, converting time strings into dates
sold['CloseDate'] = pd.to_datetime(sold['CloseDate'], errors='coerce')
sold['YearMonth'] = sold['CloseDate'].dt.to_period('M')

monthly_price = sold.groupby('YearMonth')['ClosePrice'].median()

# Rolling 3-month (seasonal) average
month_trends = monthly_price.rolling(3).mean()

# Convert PeriodIndex to Timestamp so Matplotlib can plot and format it
month_trends.index = month_trends.index.to_timestamp()

# Creating figure
fig, ax = plt.subplots(figsize=(10,5))
ax.plot(month_trends)

# Format dates as "Month Year" every 3 months
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%B %Y'))

ax.tick_params(axis="x", rotation=45)
ax.set_title("Median Home Price Over Time (3-Month Rolling Average)")
ax.set_xlabel("Time")
ax.set_ylabel("Median Price")

plt.tight_layout()
fig.savefig("median_home_price_over_time.png")
plt.show()

# Looking at Monthly Sales vs 30-Year Mortgage Rate (FRED)
monthly = (
    sold.groupby("YearMonth")
    .agg(sales=("ClosePrice", "count"),
         rate=("rate_30yr_fixed", "mean"))
    .sort_index()
    .dropna()
)
# Change index to timestamp for plotting
monthly.index = monthly.index.to_timestamp()

# Creating Figure 
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(monthly.index, monthly["sales"], width=20, color="steelblue", alpha=0.6, label="Monthly sales")
ax1.set_ylabel("Monthly sales (outliers removed)")
ax1.set_xlabel("Month")

ax2 = ax1.twinx()
ax2.plot(monthly.index, monthly["rate"], color="red", marker="o", linewidth=2, label="30-yr rate")
ax2.set_ylabel("30-yr mortgage rate (%)")

ax1.legend(loc="upper right")
ax2.legend(loc="upper left")
ax1.set_title("Monthly Sales vs 30-Year Mortgage Rate")
fig.autofmt_xdate()

fig.tight_layout()
fig.savefig("volume_vs_rate.png", dpi=150)
plt.show()

# Median price by county (top 15 bar chart)
median_price_by_county = sold.groupby('CountyOrParish')['ClosePrice'].median().nlargest(15)

# Creating Figure
plt.figure(figsize=(10, 6))
median_price_by_county.plot(kind='bar')
plt.title('Median Price by County (Top 15)')
plt.xlabel('County')
plt.ylabel('Median Close Price')
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig("median_price_by_county.png")
plt.show()

# Sale-to-list ratio distribution
sold['PriceRatio'] = sold['ClosePrice'] / sold['ListPrice']
print(sold['PriceRatio'].describe())

# Keep only realistic real estate ratios
valid_sold = sold[sold['PriceRatio'].between(0.5, 2.0)]

# Creating Figure 
plt.figure(figsize=(8, 3))
plt.boxplot(valid_sold['PriceRatio'].dropna(), vert=False, showfliers=False)
plt.axvline(1.0, color='red', linestyle='--', label='Sold at list price')
plt.title("Sale-to-List Ratio (Ratios 0.5-2.0, Outlier Points Hidden)")
plt.yticks([])
plt.xlabel("Sale-to-List Ratio")
plt.legend()

plt.tight_layout()
plt.savefig("sale_to_list_ratio.png")
plt.show()

# Creating a Heat Market Index
# Conditions: 
## 1. median days on market: low = hotter
## 2. share of homes sold above list price: higher = hotter 
## NOT using any raw sales volume because large counties can auto outrank smaller ones
## using minimum threshold (min_sales = 10) filters out noisy data

# condition 
min_sales = 10

# Dataset subset 
heat = sold.dropna(subset=["CountyOrParish", "YearMonth", "DaysOnMarket", "ClosePrice", "ListPrice"])

# Creating new heat index variables
heat_index = (
    heat.assign(above_list=lambda d: d["ClosePrice"] > d["ListPrice"])
    .groupby(["CountyOrParish", "YearMonth"])
    .agg(
        n_sales=("ClosePrice", "count"),
        median_dom=("DaysOnMarket", "median"),
        share_above_list=("above_list", "mean"),
    )
    .reset_index()
)

# Filtering by minimum sales
heat_index = heat_index[heat_index["n_sales"] >= min_sales].copy()

# Creating final heat index (0-100)
heat_index["speed"] = 1 - heat_index["median_dom"].rank(pct=True)
heat_index["competition"] = heat_index["share_above_list"].rank(pct=True)
heat_index["heat_index"] = heat_index[["speed", "competition"]].mean(axis=1) * 100

print(heat_index["heat_index"].describe().round(1))
print(heat_index.nlargest(5, "heat_index")[["CountyOrParish", "YearMonth", "n_sales", "median_dom", "heat_index"]])
print(heat_index.nsmallest(5, "heat_index")[["CountyOrParish", "YearMonth", "n_sales", "median_dom", "heat_index"]])

# Plotting Top 15 counties by average heat index
# filter counrties that have data for at least a year to avoid like incomplete data skewing 
eligible_counties= heat_index.groupby("CountyOrParish").filter(lambda g: len(g) >= 12)

# Get top 15 counties by average heat index among eligible counties
top_counties = eligible_counties.groupby("CountyOrParish")["heat_index"].mean().nlargest(15).index

# Pivot heat index data for the top counties 
pivot_heat = (
    heat_index[heat_index["CountyOrParish"].isin(top_counties)]
    .pivot(index="CountyOrParish", columns="YearMonth", values="heat_index")
)
# Sort counties from hottest avg to coolest
pivot_heat = pivot_heat.loc[pivot_heat.mean(axis=1).sort_values(ascending=False).index]

# Creating Figure
plt.figure(figsize=(12, 6))
sns.heatmap(
    pivot_heat,
    # Changing color scale for more intutiveness
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    cbar_kws={"label": "Heat Index (0–100)"}
)
plt.title("California County Market Heat Index Over Time (Top 15 Hottest Counties)")
plt.xlabel("Month")
plt.ylabel("County")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("market_heat_map.png", dpi=150)
plt.show()

# Creating a Next-Month Preductive Check
# Goal is to check whether the market heat index describes present actvity or can be aplicable for future predictions 

# Testing if a "hot" market actually means prices go up next month instead of just assuming it
price_m = (
    sold.dropna(subset=["CountyOrParish", "YearMonth", "ClosePrice"])
    .groupby(["CountyOrParish", "YearMonth"])
    .agg(med_price=("ClosePrice", "median"))
    .reset_index()
)

# Keep YearMonth and next_month as matching Period types so merge works cleanly
price_m["YearMonth"] = pd.PeriodIndex(price_m["YearMonth"], freq="M")
price_m["next_month"] = price_m["YearMonth"] + 1

nxt = price_m[["CountyOrParish", "YearMonth", "med_price"]].rename(
    columns={"YearMonth": "next_month", "med_price": "next_med_price"}
)

# Line up each county's price this month with its price the following month
price_m = price_m.merge(nxt, on=["CountyOrParish", "next_month"], how="left")
price_m["next_change"] = price_m["next_med_price"] / price_m["med_price"] - 1

# Remove statewide seasonal moves
price_m["next_change_rel"] = price_m["next_change"] - price_m.groupby("YearMonth")["next_change"].transform("median")

# Ensure matching Period type on heat_index before merging
heat_index["YearMonth"] = pd.PeriodIndex(heat_index["YearMonth"], freq="M")

test = heat_index[["CountyOrParish", "YearMonth", "heat_index", "speed", "competition"]].merge(
    price_m[["CountyOrParish", "YearMonth", "next_change", "next_change_rel"]],
    on=["CountyOrParish", "YearMonth"],
    how="inner",
).dropna()

# Using Spearman since it compares rankings, so extreme price swings don't throw it off as much
# rho close to 0 = barely any relationship, p below 0.05 = usually considered significant
print(f"County-months tested: {len(test)}")
for x in ["heat_index", "speed", "competition"]:
    for y in ["next_change", "next_change_rel"]:
        rho, p = spearmanr(test[x], test[y])
        print(f"{x:>12} vs {y:<17}: rho = {rho:+.3f}, p = {p:.3f}")

# Second view: split into four groups from coolest to hottest and compare what happened next
test["quartile"] = pd.qcut(test["heat_index"], 4, labels=["Q1 (coolest)", "Q2", "Q3", "Q4 (hottest)"])
q_summary = test.groupby("quartile", observed=True)["next_change_rel"].agg(["median", "mean", "count"])
q_summary[["median", "mean"]] *= 100
print("\nNext-Month Relative Price Change (%) by Heat Quartile:\n", q_summary.round(2))

# Takeaway: heat index did not really predict next month's price change
# (rho = +0.04, p = 0.24, and coolest vs hottest county months looked similar)
# So it describes what the market is doing now, not where prices are going