import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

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
    "before_filtering": listings_clean[listing_key_col
