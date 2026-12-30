import pandas as pd

## Mortgage Rate Join (FRED)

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

# Resample weekly rates to monthly averages
mortgage["year_month"] = mortgage["date"].dt.to_period("M")

mortgage_monthly = (
    mortgage.groupby("year_month")["rate_30yr_fixed"]
    .mean()
    .reset_index()
)

# Create a matching year_month key on the MLS datasets
# Sold records use the close month and listed records use the listing month
sold_res["CloseDate"] = pd.to_datetime(sold_res["CloseDate"], errors="coerce")
listed_res["ListingContractDate"] = pd.to_datetime(listed_res["ListingContractDate"], errors="coerce")

sold_res["year_month"] = sold_res["CloseDate"].dt.to_period("M")
listed_res["year_month"] = listed_res["ListingContractDate"].dt.to_period("M")

# Left-join the monthly rate onto each dataset
sold_with_rates = sold_res.merge(mortgage_monthly, on="year_month", how="left")
listed_with_rates = listed_res.merge(mortgage_monthly, on="year_month", how="left")

# Merge Validation
print("Sold rows without a rate:", sold_with_rates["rate_30yr_fixed"].isnull().sum())
print("Listed rows without a rate:", listed_with_rates["rate_30yr_fixed"].isnull().sum())

# Save  CSV files
sold.to_csv("../output/sold_with_rates.csv", index=False)
listings.to_csv("../output/listings_with_rates.csv", index=False)
