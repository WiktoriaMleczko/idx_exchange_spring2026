# California Housing Market Analysis

## Table of Contents
- [Findings](#findings)
- [How it's built](#how-its-built)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)

## Findings
<!-- Add findings and charts here -->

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
