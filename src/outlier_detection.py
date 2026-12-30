
import os
import pandas as pd
import matplotlib.pyplot as plt

## Week 7: Outlier Detection and Data Quality

sold = sold_feature_engineered.copy()
listed = listed_feature_engineered.copy()

# Dataset Shape before outlier removal
print("Sold dataset shape before outlier removal:", sold.shape)
print("Listed dataset shape before outlier removal:", listed.shape)

# Focus on key numerical columns: Price, Size, and Market Speed
key_cols = ['ClosePrice', 'LivingArea', 'DaysOnMarket']
sold[key_cols].describe()

# Function to identify outliers using the IQR method feach any column
def iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Boolean to flag outliers
    flag = (df[col] < lower_bound) | (df[col] > upper_bound)
    return flag, lower_bound, upper_bound

# Apply IQR function to key columns
for col in key_cols:
    flag, lower, upper = iqr(sold, col)
    print(f"Outliers detected in column '{col}': {flag.sum():,}")
    print(f"Lower bound: {lower}, Upper bound: {upper}\n")

for col in key_cols:
    flag, lower, upper = iqr(listed, col)
    print(f"Outliers detected in column '{col}': {flag.sum():,}")
    print(f"Lower bound: {lower}, Upper bound: {upper}\n")

# Combined outlier flag
sold["any_iqr_outlier_flag"] = False
for col in key_cols:
    flag, _, _ = iqr(sold, col)
    sold["any_iqr_outlier_flag"] |= flag

listed["any_iqr_outlier_flag"] = False
for col in key_cols:
    flag, _, _ = iqr(listed, col)
    listed["any_iqr_outlier_flag"] |= flag

print("Sold rows flagged as outliers:", sold["any_iqr_outlier_flag"].sum())
print("Listed rows flagged as outliers:", listed["any_iqr_outlier_flag"].sum())

#Create Clean FIltered Dataset
sold_filtered = sold[sold['any_iqr_outlier_flag'] == False]
listed_filtered = listed[listed['any_iqr_outlier_flag'] == False]

print("Sold Original:", len(sold))
print("Sold Filtered:", len(sold_filtered))
print("Listed Original:", len(listed))
print("Listed Filtered:", len(listed_filtered))
#Sold Original: 348770
#Sold Filtered: 320448
#Listed Original: 485567
#Listed Filtered: 458231

# Mean Comparison: Impact of outliers
median_compare_sold = pd.DataFrame({
    "before_filtering": sold[key_cols].median(),
    "after_filtering": sold_filtered[key_cols].median(),
})
median_compare_listed = pd.DataFrame({
    "before_filtering": listed[key_cols].median(),
    "after_filtering": listed_filtered[key_cols].median(),
})

print("Sold Median")
print(median_compare_sold)
print("Listed Median")
print(median_compare_listed)

# Making histograms for ClosePrice before and after filtering
os.makedirs("outputs/plots", exist_ok=True)

datasets = {
    "sold": (sold, sold_filtered),
    "listed": (listed, listed_filtered),
}

for name, (before, after) in datasets.items():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    before["ClosePrice"].hist(bins=50, ax=axes[0])
    axes[0].set_title(f"{name.title()} Original ClosePrice Distribution")
    axes[0].set_xlabel("ClosePrice")

    after["ClosePrice"].hist(bins=50, ax=axes[1])
    axes[1].set_title(f"{name.title()} Filtered ClosePrice Distribution")
    axes[1].set_xlabel("ClosePrice")

    fig.tight_layout()
    fig.savefig(f"outputs/plots/{name}_closeprice_before_after.png", dpi=150)
    plt.show()
    print(f"Saved outputs/plots/{name}_closeprice_before_after.png")

# Comparing the spread difference 
print(pd.DataFrame({
    "mean_before": sold[key_cols].mean(),
    "mean_after": sold_filtered[key_cols].mean(),
    "std_before": sold[key_cols].std(),
    "std_after": sold_filtered[key_cols].std(),
}))

#Saving outlier filtered dataset
sold_filtered.to_csv("sold_filtered.csv", index=False)
listed_filtered.to_csv("listed_filtered.csv", index=False)