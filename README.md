# Quantium Virtual Internship — Retail Strategy & Analytics
 
> **Program:** Quantium Data Analytics Virtual Experience (Forage)
> **Tasks Completed:** Task 1 · Task 2 · Task 3
> **Language:** Python (pandas, matplotlib, scipy, numpy)
> **Period Analysed:** July 2018 – June 2019
 
---
 
## Table of Contents
 
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Task 1 — Customer Analytics](#task-1--customer-analytics)
- [Task 2 — Experimentation & Uplift Testing](#task-2--experimentation--uplift-testing)
- [Task 3 — Analytics & Commercial Application](#task-3--analytics--commercial-application)
- [Key Findings](#key-findings)
- [DAX Measures (Power BI)](#dax-measures-power-bi)
- [File Structure](#file-structure)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)
---
 
## Project Overview
 
This project was completed as part of the **Quantium Data Analytics Virtual Internship** on Forage. The objective was to analyse chip purchasing behaviour across a supermarket chain and evaluate the performance of a new store layout trial, providing data-driven recommendations to Julia, the Category Manager for Chips.
 
The analysis follows the **Pyramid Principles** framework — leading with the key insight, supporting it with data, and closing with a clear commercial recommendation.
 
---
 
## Dataset
 
### Files Used
 
| File | Description |
|---|---|
| `QVI_purchase_behaviour.csv` | Customer loyalty card data — lifestage and premium tier |
| `QVI_transaction_data.xlsx` | Transaction-level chip purchase records |
| `task1_sol.csv` | Cleaned and merged output from Task 1 |
 
### Dataset Stats
 
| Metric | Value |
|---|---|
| Total Transactions | 246,739 |
| Total Revenue | $1,805,172 |
| Unique Customers | 71,287 |
| Unique Stores | 271 |
| Unique Brands | 28 |
| Unique Products | 105 |
| Date Range | 1 Jul 2018 – 30 Jun 2019 |
 
### Columns in `task1_sol.csv`
 
| Column | Type | Description |
|---|---|---|
| `DATE` | datetime | Transaction date |
| `STORE_NBR` | int | Store identifier |
| `LYLTY_CARD_NBR` | int | Customer loyalty card number |
| `TXN_ID` | int | Unique transaction ID |
| `PROD_NBR` | int | Product number |
| `PROD_NAME` | str | Full product name |
| `PROD_QTY` | int | Units purchased per transaction |
| `TOT_SALES` | float | Total dollar value of transaction |
| `MONTH` | int | Month number (1–12) |
| `PKT_SIZE` | int | Packet size in grams (extracted from product name) |
| `BRAND` | str | Brand name (extracted from product name) |
| `LIFESTAGE` | str | Customer lifestage segment |
| `PREMIUM_CUSTOMER` | str | Customer tier (Budget / Mainstream / Premium) |
| `PRICE_PER_UNIT` | float | TOT_SALES / PROD_QTY |
 
---
 
## Task 1 — Customer Analytics
 
### Objective
Understand customer purchasing behaviour and identify which segments drive the most value for the chip category.
 
### Steps Performed
 
**1. Data Loading & Cleaning**
```python
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
 
purchase_behaviour = pd.read_csv('QVI_purchase_behaviour.csv')
transaction_data   = pd.read_excel('QVI_transaction_data.xlsx')
```
 
**2. Data Quality Checks**
- Fixed `DATE` column: converted Excel serial number to datetime
  ```python
  df['DATE'] = pd.to_datetime(df['DATE'], unit='D', origin='1899-12-30')
  ```
- Removed non-chip products (salsa): 18,094 rows removed → 246,741 remaining
- Removed commercial bulk buyer (card `226000`): purchased 200 units twice
- Dropped 1 duplicate transaction
- Cleaned `PROD_NAME`: stripped whitespace, normalised spaces
**3. Feature Engineering**
```python
# Extract packet size from product name
df['PKT_SIZE'] = df['PROD_NAME'].str.extract(r'(\d+)').astype(int)
 
# Extract brand (first word of product name)
df['BRAND'] = df['PROD_NAME'].str.split(' ').str[0]
 
# Price per unit
df['PRICE_PER_UNIT'] = df['TOT_SALES'] / df['PROD_QTY']
 
# Year-month for time series
df['YEAR_MONTH'] = df['DATE'].dt.year * 100 + df['DATE'].dt.month
```
 
**4. Merge Datasets**
```python
data = transaction_data.merge(purchase_behaviour, on='LYLTY_CARD_NBR', how='left')
```
 
**5. Analysis Performed**
 
| Analysis | Method |
|---|---|
| Monthly transaction trends | `groupby('MONTH').count()` |
| Top stores by transactions | `groupby('STORE_NBR').count().sort_values()` |
| Transactions by packet size | `groupby('PKT_SIZE').count()` |
| Most popular brands | `groupby('BRAND').count()` |
| Top products by revenue | `groupby('PROD_NAME')['TOT_SALES'].sum()` |
| Avg units per customer by segment | `groupby(['LIFESTAGE','PREMIUM_CUSTOMER'])` |
| Avg price per unit by segment | `groupby(['PREMIUM_CUSTOMER'])['PRICE_PER_UNIT'].mean()` |
| Price difference significance | `scipy.stats.ttest_ind()` |
 
**6. Statistical Testing — T-Test**
 
To confirm price differences between tiers are real (not random):
 
```python
from scipy import stats
 
premium_price    = data[data['PREMIUM_CUSTOMER'] == 'Premium']['PRICE_PER_UNIT']
mainstream_price = data[data['PREMIUM_CUSTOMER'] == 'Mainstream']['PRICE_PER_UNIT']
budget_price     = data[data['PREMIUM_CUSTOMER'] == 'Budget']['PRICE_PER_UNIT']
 
# Premium vs Mainstream
t, p = stats.ttest_ind(premium_price, mainstream_price)
# t = -11.09,  p = 0.0000  → SIGNIFICANT
 
# Premium vs Budget
t, p = stats.ttest_ind(premium_price, budget_price)
# t = 2.01,    p = 0.0439  → SIGNIFICANT
 
# Mainstream vs Budget
t, p = stats.ttest_ind(mainstream_price, budget_price)
# t = 14.25,   p = 0.0000  → SIGNIFICANT
```
 
All three pairs are statistically significant at α = 0.05.
 
---
 
## Task 2 — Experimentation & Uplift Testing
 
### Objective
Evaluate whether the new store layout trial (stores 77, 86, 88) drove a significant increase in chip sales compared to matched control stores.
 
### Trial Period
| Period | Dates |
|---|---|
| Pre-Trial | July 2018 – January 2019 |
| Trial | February 2019 – April 2019 |
| Post-Trial | May 2019 – June 2019 |
 
### Control Store Selection Method
 
For each trial store, a control store was matched using **Pearson Correlation** on:
- Monthly total sales (`TOT_SALES`)
- Monthly unique customers (`LYLTY_CARD_NBR`)
```python
import numpy as np
 
def find_control_store(trial_store_nbr, pre_trial_data):
    other_stores = pre_trial_data[
        pre_trial_data['STORE_NBR'] != trial_store_nbr
    ]['STORE_NBR'].unique()
 
    best_score   = -1
    best_control = None
 
    trial_metrics = pre_trial_data[pre_trial_data['STORE_NBR'] == trial_store_nbr]\
        .groupby('YEAR_MONTH').agg({'TOT_SALES': 'sum', 'LYLTY_CARD_NBR': 'nunique'})\
        .reset_index()
 
    for store in other_stores:
        control_metrics = pre_trial_data[pre_trial_data['STORE_NBR'] == store]\
            .groupby('YEAR_MONTH').agg({'TOT_SALES': 'sum', 'LYLTY_CARD_NBR': 'nunique'})\
            .reset_index()
 
        if len(trial_metrics) < 2 or len(control_metrics) < 2:
            continue
        try:
            corr_sales = np.corrcoef(
                trial_metrics['TOT_SALES'].values,
                control_metrics['TOT_SALES'].values
            )[0, 1]
            corr_cust  = np.corrcoef(
                trial_metrics['LYLTY_CARD_NBR'].values,
                control_metrics['LYLTY_CARD_NBR'].values
            )[0, 1]
            avg_corr = (corr_sales + corr_cust) / 2
            if avg_corr > best_score:
                best_score   = avg_corr
                best_control = store
        except:
            continue
 
    return best_control, best_score
```
 
### Control Store Results
 
| Trial Store | Control Store | Correlation Score | Match Quality |
|---|---|---|---|
| Store 77 | Store 233 | 0.970 | ✅ Excellent |
| Store 86 | Store 155 | 0.849 | ✅ Good |
| Store 88 | Store 14  | 0.723 | ⚠️ Adequate |
 
### Trial Assessment Method
 
1. **Scale** control store sales to match pre-trial trial store level
2. **Calculate** percentage difference between scaled control and trial store each month
3. **Compute** standard deviation of percentage difference in pre-trial period
4. **Compare** trial period t-values against 95th percentile of t-distribution (df = 7)
```python
# Scaling factor
scaling_factor = (
    pre_trial[pre_trial['STORE_NBR'] == trial_store]['TOT_SALES'].sum() /
    pre_trial[pre_trial['STORE_NBR'] == control_store]['TOT_SALES'].sum()
)
 
# Percentage difference
pct_diff = abs(control_sales - trial_sales) / control_sales
 
# Standard deviation from pre-trial period
std_dev = pct_diff[pct_diff['YEAR_MONTH'] < 201902]['percentageDiff'].std()
 
# T-value
t_value = (pct_diff - 0) / std_dev
 
# 95th percentile threshold (df=7)
from scipy.stats import t
threshold = t.ppf(0.95, df=7)  # = 1.895
```
 
### Trial Results
 
| Store | Sales Uplift | Customer Uplift | Verdict |
|---|---|---|---|
| Store 77 | ✅ Significant (2 of 3 months) | ✅ Significant | **Roll out** |
| Store 86 | ❌ Not significant | ✅ Significant (all 3 months) | **Investigate first** |
| Store 88 | ✅ Significant (2 of 3 months) | ✅ Significant | **Roll out** |
 
> **Store 86 anomaly:** Customer traffic increased significantly but sales did not. Possible cause: promotional pricing during trial compressed basket value. Recommend auditing pricing conditions before rollout decision.
 
---
 
## Task 3 — Analytics & Commercial Application
 
### Deliverable
A PowerPoint presentation to Julia (Category Manager) built on the **official Quantium brand template**, following the Pyramid Principles framework.
 
### Presentation Structure
 
| Slide | Content |
|---|---|
| 1 | Cover — Category Review: Chips, May 2026 |
| 2 | Data privacy & security (Quantium boilerplate) |
| 3 | Executive Summary — Task 1 & Task 2 key findings |
| 4 | Section divider — 01 Category |
| 5 | Monthly transaction trend chart + key callout |
| 6 | Customer segment insight + avg units per customer chart |
| 7 | Control store matching — Store 77 pre-trial chart |
| 8 | Section divider — 02 Trial Store Performance |
| 9 | Control store matching — Store 86 pre-trial chart |
| 10 | Trial performance — Store 88 pre-trial chart |
| 11 | Disclaimer |
 
### Cover Email to Julia
 
> Subject: Chip Category Review — Analytics Report
>
> Hi Julia,
>
> Please find attached our analytics report for the chip category, covering customer purchasing behaviour and the trial store performance assessment.
>
> Key highlights: Mainstream and Budget Families are the highest volume purchasers. Trial stores 77 and 88 showed statistically significant sales uplift. Store 86 needs further investigation before a rollout decision is made.
>
> Kind regards,
> [Your Name] — Retail Analytics, Quantium
 
---
 
## Key Findings
 
### Task 1 — Customer Behaviour
 
| Finding | Detail |
|---|---|
| 🏆 Highest avg units/customer | Mainstream Older Families — **9.26 units** |
| 💰 Highest total revenue segment | Young Singles/Couples Mainstream — **$147,582** |
| 📦 Most popular pack size | **175g** — 66,389 transactions (26.9% of all) |
| 🏪 Top store | **Store 226** — 1,916 transactions |
| 🥇 Top brand by revenue | **Kettle** — $390,240 |
| 🥇 Top product by revenue | Dorito Corn Chp Supreme 380g — **$39,052** |
| 📈 Peak month | **December** — 21,225 transactions |
| 📉 Trough month | **February** — 19,005 transactions |
| 💲 Price: Mainstream vs Budget | **+$0.07/unit** (p = 0.0000, significant) |
| 💲 Price: Premium vs Budget | **+$0.01/unit** (p = 0.0439, significant) |
 
### Task 2 — Trial Performance
 
| Finding | Detail |
|---|---|
| ✅ Stores with significant uplift | Store 77 and Store 88 |
| ❌ No sales uplift | Store 86 (despite more customers) |
| 📊 Control matching method | Pearson Correlation on monthly sales + customers |
| 📐 Statistical threshold | 95th percentile of t-distribution, df = 7 |
 
---
 
## DAX Measures (Power BI)
 
```dax
-- Total Sales
Total Sales = SUM(task1_sol[TOT_SALES])
 
-- Total Transactions
Total Transactions = COUNTROWS(task1_sol)
 
-- Unique Customers
Total Customers = DISTINCTCOUNT(task1_sol[LYLTY_CARD_NBR])
 
-- Avg Price Per Unit
Avg Price Per Unit = AVERAGE(task1_sol[PRICE_PER_UNIT])
 
-- Avg Units Per Customer
Avg Units Per Customer =
DIVIDE(SUM(task1_sol[PROD_QTY]), DISTINCTCOUNT(task1_sol[LYLTY_CARD_NBR]), 0)
 
-- Revenue Per Customer
Revenue Per Customer =
DIVIDE(SUM(task1_sol[TOT_SALES]), DISTINCTCOUNT(task1_sol[LYLTY_CARD_NBR]), 0)
 
-- Avg Transactions Per Customer
Avg Txn Per Customer =
DIVIDE(DISTINCTCOUNT(task1_sol[TXN_ID]), DISTINCTCOUNT(task1_sol[LYLTY_CARD_NBR]), 0)
 
-- Top Store Number
Top Store Number =
CALCULATE(
    SELECTEDVALUE(task1_sol[STORE_NBR]),
    TOPN(1, ALL(task1_sol[STORE_NBR]), CALCULATE(COUNTROWS(task1_sol)), DESC)
)
 
-- Top Brand
Top Brand =
CALCULATE(
    SELECTEDVALUE(task1_sol[BRAND]),
    TOPN(1, ALL(task1_sol[BRAND]), CALCULATE(SUM(task1_sol[TOT_SALES])), DESC)
)
 
-- Top Package Size
Top Package Size =
CALCULATE(
    SELECTEDVALUE(task1_sol[PKT_SIZE]),
    TOPN(1, ALL(task1_sol[PKT_SIZE]), CALCULATE(COUNTROWS(task1_sol)), DESC)
)
 
-- Price Gap Mainstream vs Budget
Avg Price Mainstream =
CALCULATE(AVERAGE(task1_sol[PRICE_PER_UNIT]), task1_sol[PREMIUM_CUSTOMER] = "Mainstream")
 
Avg Price Budget =
CALCULATE(AVERAGE(task1_sol[PRICE_PER_UNIT]), task1_sol[PREMIUM_CUSTOMER] = "Budget")
 
Price Gap Main vs Budget = [Avg Price Mainstream] - [Avg Price Budget]
```
 
---
 
## File Structure
 
```
quantium-internship/
│
├── data/
│   ├── QVI_purchase_behaviour.csv      # Raw customer data
│   ├── QVI_transaction_data.xlsx       # Raw transaction data
│   └── task1_sol.csv                   # Cleaned merged dataset (Task 1 output)
│
├── notebooks/
│   ├── Task1.ipynb                     # Customer analytics
│   └── Task2.ipynb                     # Uplift testing
│
├── outputs/
│   ├── Quantium_Template_Final.pptx    # Task 3 presentation
│   ├── quantium_dashboard.html         # Interactive HTML dashboard
│   └── PowerBI_Dashboard_Guide.md      # Power BI setup guide
│
└── README.md
```
 
---
 
## How to Run
 
**1. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scipy openpyxl
```
 
**2. Run Task 1**
```bash
jupyter notebook notebooks/Task1.ipynb
```
or as a script:
```bash
python task1.py
```
 
**3. Run Task 2**
```bash
jupyter notebook notebooks/Task2.ipynb
```
 
**4. View HTML Dashboard**
 
Open `outputs/quantium_dashboard.html` in any browser — no server needed.
 
**5. Power BI Dashboard**
 
- Open Power BI Desktop
- Get Data → CSV → select `data/task1_sol.csv`
- Follow `outputs/PowerBI_Dashboard_Guide.md` step by step
---
 
## Technologies Used
 
| Tool | Purpose |
|---|---|
| Python 3 | Data cleaning, analysis, visualisation |
| pandas | Data manipulation and aggregation |
| numpy | Correlation calculations, statistical arrays |
| matplotlib | Charts and visualisations |
| scipy.stats | T-tests for price significance |
| Power BI Desktop | Interactive dashboards (3 pages) |
| Chart.js | HTML interactive dashboard |
| PowerPoint | Task 3 client presentation |
| Quantium Brand Template | Official presentation format |
 
---
 
## Author
 
Built as part of the **Quantium Data Analytics Virtual Experience Program** on [Forage](https://www.theforage.com/).
 
---
 
*Classification: Confidential · Quantium Retail Analytics*
 
