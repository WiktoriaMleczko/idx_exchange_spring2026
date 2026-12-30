import pandas as pd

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
