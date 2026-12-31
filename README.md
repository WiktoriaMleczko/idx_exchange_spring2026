# California Housing Market Analysis
### Overview
This project looks at California's residential real estate market using MLS sold and listing data from January 2024 to April 2026. A Python pipeline cleans the data, adds mortgage rates and tests a market Heat Index.

You can explore:
- How monthly sales moved alongside mortgage rates
- How prices and selling speed differ by county
- Which markets ran hottest, and whether that predicted price changes
- Interactive [dashboards](#dashboards) to filter by city, county, postal code or property subtype

## Table of Contents
- [Findings](#findings)
- [Dashboards](#dashboards)
- [How it's built](#how-its-built)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)

## Findings
### Key metrics
| Metric | Value |
| --- | --- |
| Cleaned sales | 348,769 |
| Median close price | $785,000 |
| Median price per sq ft | $527 |
| Median days on market | 16 |
| Typical sale-to-list ratio* | 1.00 |

*After outlier removal; the other metrics are before it.

### Sales and mortgage rates
<p align="center">
  <img src="src/outputs/plots/volume_vs_rate.png" alt="Monthly sales and 30-year mortgage rate" width="80%">
</p>

The busiest month, May 2024 (about 14,700 sales), also had the highest mortgage rate at about 7.1%. January 2026 had a much lower rate, about 6.1%, but the fewest sales at about 7,200. Lower rates did not automatically mean more sales, and the time of year seems to matter a lot. Sales counts exclude outliers.

### County comparison
<p align="center">
  <img src="src/outputs/plots/median_price_by_county.png" alt="Median price by county" width="80%">
</p>

Home prices are right-skewed, so I compare counties using medians. San Mateo and Santa Clara had the highest prices, and homes there typically sold in 10 to 12 days, compared with 20 to 24 in Riverside and San Bernardino.

### Heat Index test
<p align="center">
  <img src="src/outputs/plots/market_heat_map.png" alt="County market heat index" width="80%">
</p>

I built the Heat Index from median days on market and the share of homes sold above list price. To test whether a "hot" market means prices go up next month, I used Spearman correlation, since it compares rankings and extreme price swings don't throw it off as much. The index did not really predict next month's relative price change (rho = +0.04, p = 0.24), so it describes what the market is doing now, not where prices are going.

### Recommendations
- Buyers should look at how quickly homes sell in their county before making an offer. In faster markets like Santa Clara (median 10 days on market), it helps to be pre-approved and ready to offer above list price. In slower ones like Riverside (24 days), there may be more room to negotiate.
- Sellers should look at recent sales in their county when setting a price and timeline, since the typical home sold at list price but selling speed varied by county.
- Analysts and Brokerages should explore seasonal demand when planning staffing and marketing, since sales dropped each January and rose in spring and summer and for forecast prices. I would recommend testing the Heat Index over a longer period and further ahead, such as three or six months, and consider adding factors like inventory, since it showed no significant relationship with next month's relative price change (p = 0.24). For now, it is best used to compare current conditions.

## Dashboards
Further explore the data in Tableau, with filters for city, county, postal code and property subtype.

- [Market Analysis](https://public.tableau.com/app/profile/wiktoria.mleczko/viz/IDXExchangeMarketAnalysis_17814914290340/MedianClosePricebyCounty): prices, days on market, listings and sales
- [Competitive Analysis](https://public.tableau.com/app/profile/wiktoria.mleczko/viz/IDXExchangeCompetitiveAnalysis_17814970291810/AgentPerformancebyCity): agents, listing offices and city performance

## How it's built
The pipeline is written in Python with `pandas`, `NumPy`, `Matplotlib`, `seaborn` and `SciPy`.

| Step | Script | What it does |
| --- | --- | --- |
| 1. Load | `load.py` | Combines the monthly CSVs and keeps residential properties |
| 2. Explore | `eda.py` | Checks missing values and plots distributions |
| 3. Add rates | `mortgage_rate_join.py` | Joins monthly average 30-year mortgage rates from FRED |
| 4. Clean | `clean_datasets.py` | Handles invalid values, dates and coordinates |
| 5. Engineer features | `feature_engineering.py` | Adds price per square foot, sale-to-list ratio and timing fields, and summarizes counties, offices and agents |
| 6. Remove outliers | `outlier_detection.py` | Applies the IQR method to price, living area and days on market |
| 7. Visualize | `visualizations.ipynb` | Charts trends, builds the Heat Index and tests whether it predicts price changes |

## Data
The raw MLS files were provided through IDX Exchange's CRMS system and are company property, so they <ins>aren't included</ins> in this repository. To run the pipeline, you'll need to request access or use your own monthly MLS CSV exports with the same columns, placed here:

- `src/data/sold_all/`: all monthly sold CSVs
- `src/data/listed_all/`: all monthly listing CSVs

This analysis used 28 sold and 28 listing CSVs covering January 2024 to April 2026.

The pipeline also uses the 30-year fixed mortgage rate ([MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US)) from FRED. The script downloads it automatically, so you don't need to add a file or an API key.

## Installation
For this project, you'll need Python 3, Git and an internet connection. In a terminal, run:

```bash
git clone https://github.com/WiktoriaMleczko/idx_exchange_spring2026.git
cd idx_exchange_spring2026
python3 -m venv .venv
source .venv/bin/activate      # for Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
**Note:** Without the raw MLS files, you most likely won't be able to reproduce the results.

If you have access to the files, first add them as described in [Data](#data). Then run the whole pipeline:

```bash
cd src
python main.py
```

The pipeline displays several visualizations, so close each chart window to let the script continue.

Alternatively, you can run it step by step. From inside `src/`, run these in order:

```bash
python load.py
python eda.py
python mortgage_rate_join.py
python clean_datasets.py
python feature_engineering.py
python outlier_detection.py
```

Then open `visualizations.ipynb` and run all cells.

## Outputs
All paths are relative to `src/`.

| Location | Contents |
| --- | --- |
| `data/` | Intermediate and cleaned datasets (not included in the repo) |
| `outputs/` | Summary tables for counties, listing offices and agents |
| `outputs/plots/` | Charts of price trends, county prices, sale-to-list ratios, mortgage rates, market heat and outlier removal |
