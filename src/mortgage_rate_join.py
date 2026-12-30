import pandas as pd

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
