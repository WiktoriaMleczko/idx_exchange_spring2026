import pandas as pd
import numpy as np

### Week 4: Data Cleaning

# Load datasets and create local copies
sold_clean = sold_with_rates.copy()
listed_clean = listed_with_rates.copy()

print("Sold rows before cleaning:", len(sold_clean))
print("Listed rows before cleaning:", len(listed_clean))
# Sold rows before cleaning: 381849
# Listed rows before cleaning: 514651

# Convert date columns to datetime and summarize missing values
date_cols = [
    "CloseDate",
    "PurchaseContractDate",
    "ListingContractDate",
    "ContractStatusChangeDate"
]

for name, df in [("sold", sold_clean), ("listed", listed_clean)]:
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

# Convert all numeric columns to appropriate date types
numeric_cols = [
    'ClosePrice', 'ListPrice', 'OriginalListPrice',
    'LivingArea', 'LotSizeAcres',
    'BedroomsTotal', 'BathroomsTotalInteger',
    'DaysOnMarket', 'Latitude', 'Longitude'
]

for df in (sold_clean, listed_clean):
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove duplicate columns
dup_cols_sold = [col for col in sold_clean.columns if col.endswith(".1")]
sold_clean = sold_clean.drop(columns=dup_cols_sold)

dup_cols_listed = [col for col in listed_clean.columns if col.endswith(".1")]
listed_clean = listed_clean.drop(columns=dup_cols_listed)

# Drop sold rows missing the key dates
sold_clean = sold_clean[
    sold_clean["CloseDate"].notna() &
    sold_clean["ListingContractDate"].notna()
].copy()

# Remove invalid or duplicate data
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

# Listed Dataset Cleaning
listed_before_rows = len(listed_clean)

listed_clean = listed_clean[
    (listed_clean['ListPrice'] > 0) &
    (listed_clean['LivingArea'] > 0) &
    (listed_clean['DaysOnMarket'] >= 0) &
    (listed_clean['BedroomsTotal'] >= 0) &
    (listed_clean['BathroomsTotalInteger'] >= 0)
].copy()
listed_after_rows = len(listed_clean)

print("Rows before:", listed_before_rows)
print("Rows after:", listed_after_rows)
print("Rows removed:", listed_before_rows - listed_after_rows)


# Flag invalid date consitencies (in CloseDate and ListingContractDate)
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

# Since a listed property may not have CloseDate yet, just flag inconsistencies
listed_clean["listing_after_close_flag"] = (
    listed_clean["ListingContractDate"].notna() &
    listed_clean["CloseDate"].notna() &
    (listed_clean["ListingContractDate"] > listed_clean["CloseDate"])
)

listed_clean["purchase_after_close_flag"] = (
    listed_clean["PurchaseContractDate"].notna() &
    listed_clean["CloseDate"].notna() &
    (listed_clean["PurchaseContractDate"] > listed_clean["CloseDate"])
)

listed_clean["negative_timeline_flag"] = (
    listed_clean["ListingContractDate"].notna() &
    listed_clean["PurchaseContractDate"].notna() &
    (listed_clean["ListingContractDate"] > listed_clean["PurchaseContractDate"])
)

print(listed_clean[['listing_after_close_flag',
                    'purchase_after_close_flag',
                    'negative_timeline_flag']].sum())
# listing_after_close_flag: 69
# purchase_after_close_flag: 264
# negative_timeline_flag: 258


# Do a coordinate check, drop bad sold rows, flag listed rows with issues
for df in (sold_clean, listed_clean):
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
print("Final listed rows:", len(listed_clean))

# Save cleaned datasets
sold_clean.to_csv("sold_clean_week4_5.csv", index=False)
listed_clean.to_csv("listed_clean_week4_5.csv", index=False)