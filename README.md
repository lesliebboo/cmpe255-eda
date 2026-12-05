# CMPE-255 — Exploratory Data Analysis (Parts 1 and 2)

**Course:** CMPE-255 Data Mining, Fall 2026, San Jose State University
**Author:** Weihao Fu
**Assignment:** EDA, Parts 1 and 2 (500 points) — due Tuesday, December 1, 2026, 23:59 PT
**Submission:** this repository URL (Canvas: Website URL)

## Overview

This repository contains the complete Part 1 work for two datasets:

1. **Tabular dataset** — Airbnb listings in New York City: detailed exploratory
   data analysis and visualization, data cleaning and preprocessing, clustering,
   anomaly elimination, feature processing and selection, and regression modeling
   with AutoML (`autoviml`) to predict the nightly **price**.
2. **Time series dataset** — daily minimum temperatures in Melbourne, Australia
   (1981–1990): the same pipeline, with lag/rolling features and a
   chronological train/test split, to predict the **next-day minimum
   temperature**.

Each dataset has one fully executed Jupyter notebook. Every step is explained
in markdown inside the notebooks, so the notebooks themselves are the record
of what was done and why.

## Datasets

| # | Dataset | Source | Rows | Target |
|---|---------|--------|------|--------|
| (i) | Airbnb NYC listings, snapshot 2026-09-14 | Inside Airbnb, CC BY 4.0 — https://data.insideairbnb.com/united-states/ny/new-york-city/2026-09-14/data/listings.csv.gz | 29,918 listings × 90 columns | `price` (nightly price, USD) — regression |
| (ii) | Daily minimum temperatures, Melbourne, 1981–1990 | Public mirror of the classic dataset — https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv | 3,650 days × 2 columns (`Date`, `Temp`) | next-day `Temp` — regression |

Notes on the data:

- The Airbnb snapshot is the current Inside Airbnb release for New York City
  (September 2026). Older dated URLs on the same host now return 403, so the
  working snapshot is 2026-09-14.
- The Melbourne file is the well-known `daily-min-temperatures.csv` used in
  time-series textbooks; it has no missing values.

## Repository structure

```
.
├── README.md
├── tabular-airbnb/
│   ├── airbnb_eda_automl.ipynb      # executed notebook (51 cells)
│   ├── build_notebook.py            # script that generates the notebook
│   └── listings.csv.gz              # raw data (Inside Airbnb, 2026-09-14)
├── timeseries-melbourne-temp/
│   ├── melbourne_temp_eda_automl.ipynb  # executed notebook (39 cells)
│   ├── build_notebook.py                # script that generates the notebook
│   └── daily-min-temperatures.csv       # raw data
└── scripts/
    ├── video-script-airbnb.md           # narration script, video 1
    └── video-script-melbourne-temp.md   # narration script, video 2
├── part2-agentic-eda/
│   ├── ai_data_science_team_eda.ipynb  # executed Part 2 notebook (37 cells)
│   ├── build_notebook.py                # script that generates the notebook
│   ├── run_part2_agent.py               # 11-step agent run (steps 00-10)
│   ├── retry_artifacts.py               # artifact re-runs (01b, 03b, 04b, 06b, 08b, 09b)
│   ├── retry_funnel_and_direct.py       # funnel retry 04c + direct tool calls
│   ├── install_llama3.2_manual.sh       # manual llama3.2 model install
│   └── agent_outputs/                   # per-step JSON records + saved artifacts
```

## How to run

Python environment: the notebooks were built and executed with the virtual
environment at `/home/hatch/workspace/cmpe256-agentic-coworkers/.venv/bin/python`
(pandas 3.0.6, numpy 1.26.4, scikit-learn 1.5.2, matplotlib, seaborn,
`autoviml` 0.2.2, Jupyter/nbconvert).

To re-run a notebook:

1. Place the data file next to the notebook (same folder), or keep the
   workspace path the notebook falls back to. The first code cell prefers a
   data file in the notebook's own folder and falls back to the absolute
   workspace path.
2. Execute with nbconvert:
   ```
   python -m jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb
   ```
   (In Google Colab, upload the notebook and the data file into the same
   folder and run all cells.)

### Environment notes (reproducibility)

`autoviml` 0.2.2 predates the current stack, so two small compatibility fixes
were needed in this environment, both documented inside the notebooks:

- **Python 3.12 removed `distutils`**, which `autoviml` imports at module
  level (`from distutils.version import LooseVersion`). A minimal
  `distutils.version` shim (providing `LooseVersion`/`StrictVersion`) was
  added to the venv's `site-packages`.
- **IPython 9 removed `display` from `IPython.core.display`**, which
  `autoviml` also imports. IPython was pinned to 8.18.1 in this venv.
- **pandas 3 defaults string columns to `str` dtype**, which autoviml 0.2.2
  does not recognise as categorical (it crashes with
  `TypeError: unsupported operand type(s) for -: 'str' and 'int'`). Before
  calling AutoML, string/categorical columns are cast to `object` dtype, and
  raw datetime columns are never passed to AutoML (dates are engineered into
  numeric features first).

Installing `autoviml` also downgraded numpy, pandas, scikit-learn and scipy
in this shared venv (autoviml 0.2.2 pins older versions); the notebooks were
built and verified against the resulting versions listed above.

## Results summary

### (i) Airbnb NYC — predict nightly price

- **Rows:** 29,918 raw → 19,406 with an observed price → **17,400 after
  anomaly removal**. Train/test: 13,920 / 3,480 (80/20, `random_state=42`).
- **Cleaning:** `price` parsed from strings like `'$164.55'` to float.
  10,512 listings (~35%) have no price; investigation showed these are
  overwhelmingly inactive/unbookable listings (99.9% of the 7,018
  zero-availability listings have no price; they average 18.0 vs 41.7 reviews
  and 69 vs 254 available days). The target was never imputed — those rows
  were dropped for modelling only. 13 columns are 100% empty in this snapshot
  (including `host_since`, so no host-age feature could be built).
  Engineered: `days_since_last_review`, `listing_age_days`, `has_reviews`,
  `bathrooms_num`, `amenities_count`. No duplicate rows.
- **Clustering:** KMeans, k = 2 (silhouette 0.291, clearly best; k = 3–8 all
  0.10–0.13). Cluster 0 (3,087 listings): large listings, 6.25 accommodates,
  2.74 bedrooms, 83.6% entire homes, mean price $596.63. Cluster 1 (16,319):
  smaller listings, 46.1% entire homes, mean price $255.98.
- **Anomalies:** IQR on price (Q1 $103.68, Q3 $337.00, upper bound $686.98)
  removed 1,650 rows (8.5%); IsolationForest (contamination 0.02) removed 356
  more. Total removed 2,006 (10.3%); max price $31,537.82 → $686.47.
- **Features:** 20 selected by SelectKBest (F-test) from 47 candidates
  (location, size, availability, reviews, amenities, room type, borough,
  property type).
- **AutoML (autoviml):** best model is a **weighted-average ensemble of 5
  regressors — test RMSE $95.61, MAE $65.75, R² 0.5682**. Best single model
  returned: LinearSVR (RMSE $111.65, MAE $72.12, R² 0.4111). Test median price
  $163.12, so the best MAE is 40.3% of the median price. Metrics were
  recomputed independently with sklearn from autoviml's predictions.

### (ii) Melbourne temperatures — predict next-day minimum temperature

- **Rows:** 3,650 raw days → final modelling frame **3,621 rows**. Train
  2,892 (1981-01-01–1988-12-31), test 729 (1989-01-01–1990-12-31) —
  chronological split, no shuffling, to avoid leakage.
- **Cleaning:** no missing values and no duplicated dates, but **2 dates were
  missing from the calendar (1984-12-31 and 1988-12-31)** — reindexed to a
  full daily calendar and filled by linear time interpolation; every observed
  value untouched. Lag features 1/2/3/7/14 days and 7/30-day rolling means
  computed on `shift(1)` so no future information leaks into the target
  (next-day temperature).
- **Clustering:** months clustered by monthly profile (mean/min/max/std),
  k = 3 (elbow bends at 3; silhouette 0.405). Sizes 58/23/39 months: cold
  winter months (mean 8.42 °C), hot-variable months (14.00 °C, max 21.94 °C),
  mild-warm months (13.69 °C).
- **Anomalies:** IQR on Temp (fences −0.25 to 22.55 °C) flagged 13 values, all
  hot days in Jan/Feb/Nov/Dec; **0 rows removed, 13 values winsorized (capped)
  at 22.55 °C**. Winter minima near 0 °C were kept as real values. Mean
  changed 11.180 → 11.174 °C.
- **Features:** SelectKBest (fit on train only) top-6 plus seasonal context:
  `Temp, roll_mean_30, roll_mean_7, lag_1, lag_2, lag_3, month, season, doy`.
  autoviml's own selection kept `Temp, roll_mean_30, doy, season, month`.
- **AutoML (autoviml):** best model **LinearSVR — test RMSE 2.231 °C,
  MAE 1.756 °C, R² 0.705**. Naive persistence baseline (tomorrow = today):
  RMSE 2.483 °C, MAE 1.955 °C — the model improves RMSE by 10.1%. Metrics
  recomputed independently with sklearn from autoviml's predictions.

## Part 2 — Agentic EDA with ai-data-science-team

Part 2 repeats the exploration with an AI agent instead of by hand, using the
tool from slide 226 of the course deck (*Fall 2026 cmpe 255 2. Data
Preparation*): **business-science/ai-data-science-team** (open-source Python
library, Beta 0.0.0.9017), specifically its **EDA Tools Agent**
(`describe_dataset`, `explain_data`, `visualize_missing`,
`generate_correlation_funnel`, `generate_sweetviz_report`). The agent is
driven by **llama3.2 (3.2B, Q4_K_M) running locally through Ollama 0.40.19**
— no cloud API key, no data leaves the machine (temperature 0, context 2048
tokens, recursion limit 10). Full journey, with verbatim agent quotes and the
real artifacts next to them, is in the executed notebook
`part2-agentic-eda/ai_data_science_team_eda.ipynb` (37 cells, 0 errors); the
run scripts and per-step JSON records are in `part2-agentic-eda/`.

**Environment.** A separate venv (`~/workspace/cmpe255-eda/part2/.venv`,
Python 3.12.3) so Part 1 stays untouched: ai-data-science-team 0.0.0.9017
with the `[data_science]` extra (sweetviz 2.3.3, missingno 0.5.2, pytimetk
2.5.3), langchain 1.5.2, langgraph 1.2.24, langchain_ollama 1.2.0. Ollama's
own download path stalled on this VM, so the llama3.2 blobs were fetched with
curl, SHA-256 verified, and placed in the model store by hand
(`install_llama3.2_manual.sh`). One fix in the run script: the shell's proxy
variables break `langchain_ollama` import (`httpx.InvalidURL: Invalid port:
':1]'` from bracketed IPv6 literals in `NO_PROXY`), so the script strips all
`*_PROXY` variables and sets `NO_PROXY` to `localhost,127.0.0.1` before
importing.

**Run.** 18 steps, 2026-11-28 04:26–04:50 PT, 18.9 minutes of agent time:
11 steps (00–10) plus retries — 01b/06b to capture the describe CSVs, 03b/08b
for the missing-data plots, 04b/04c for the Airbnb funnel, 09b for the
Melbourne funnel. 16 steps ok, 2 errors (both the Airbnb funnel, both fixed
on the third attempt).

**Key findings.**
- **Describe agrees with Part 1.** Airbnb: 29,918 x 90, `price` a string with
  19,406 non-null values (10,512 missing, 35.1%), `instant_bookable` and
  `host_since` count 0 (100% null). Melbourne: Temp mean 11.18 °C, std 4.07,
  range 0.0–26.3 °C, 1981-01-01 to 1990-12-31 — identical to Part 1.
- **The agent missed the 2 missing calendar dates (1984-12-31, 1988-12-31).**
  Its tools report 0.00% missing for Melbourne, correctly at the cell level —
  but the two days have no row at all, so no describe/explain/missing-data
  tool can see them. Only Part 1's manual reindex to a daily range finds them.
- **Missing data, seen properly.** The agent returned no plots for
  `visualize_missing` in 4 of 4 attempts (see below); the same tool called
  directly produced the matrix/bar/heatmap plots. They show the 13 all-null
  columns as full white stripes, the review-score and price-quote blocks
  missing together (heatmap near +1), and per-row completeness of 54–77 of
  90 columns — structured missingness, matching Part 1.
- **Correlation funnel (Airbnb, target = highest-price bin $322.2–$31,537.8).**
  Real top signals from the saved CSV: `minimum_nights` 1–25.2 at +0.387,
  `minimum_nights` 25.2–30 at −0.363, `accommodates` 4–16 at +0.277,
  `longitude` −74.3 to −74.0 at +0.242 (a borough proxy). Directionally
  consistent with Part 1's regression, but coarser — it answers "what
  distinguishes the most expensive listings?", not "what is the price?".
- **Correlation funnel (Melbourne) is meaningless.** 3,654 rows, almost all
  one-day `Date` bins correlating about ±0.03; the only real bars are the
  `Temp` bins themselves. A 2-column time series has nothing for a funnel to
  work with.
- **Sweetviz reports** saved for both datasets
  (`agent_outputs/05_airbnb_sweetviz/airbnb_sweetviz.html`, 1,886,154 bytes;
  `agent_outputs/10_melbourne_sweetviz/melbourne_sweetviz.html`, 579,026
  bytes). Open in a browser.

**What failed — stated plainly, because the notebook shows it.**
- The model's narration **invents numbers**: steps 04c and 09 both report the
  same canned correlations (0.85 / 0.78 / 0.72 / 0.65, bottom −0.28 / −0.25 /
  −0.22 / −0.19) with made-up p-values, regardless of the artifact. Step 02
  invents a column grouping (9 + 20 + 30 + 30 = 89, not 90) and example code
  that would fail (`groupby('neighbourhood')['price'].mean()` — no such
  column, and `price` is a string). Never quote the model's reply as a result;
  read the saved artifact.
- `visualize_missing` artifacts were dropped by the agent framework in 4 of 4
  attempts; the model then hallucinated about the `n_sample` parameter with
  invented placeholder code (`visualize_missing(data_raw=my_dataset)`) instead
  of summarizing. The tool itself works when called directly.
- The funnel needs complete cases and the agent did not know it. Attempt 04:
  `ValueError: Error binarize(): The following columns contain missing values:
  bedrooms, beds, bathrooms_text, minimum_nights, reviews_per_month,
  instant_bookable`. Attempt 04b used a complete-case frame that was 0 rows
  (`instant_bookable` is 100% null, so `dropna()` emptied it):
  `ValueError: Error in correlate(): 'price' not found in the DataFrame
  columns.` Attempt 04c fixed the frame (drop `instant_bookable`,
  fill `reviews_per_month` with 0, drop the remaining 1,046 incomplete rows:
  19,406 → 18,360 rows) and worked; a direct tool call on the same frame gave
  a byte-identical CSV and PNG.
- The agent did **no modeling or clustering** — the EDA Tools Agent has no
  such tool — so Part 1's KMeans and autoviml results have no agent
  counterpart. The `generate_dtale_report` tool was never called (dtale not
  installed).

## Video walkthroughs

Two walkthrough videos (one per notebook) explain the code and the user
journey — what the analysis does, why each step exists, and how to read the
results. Narration scripts are in `scripts/`.

- Airbnb NYC walkthrough — https://www.youtube.com/watch?v=vExnPiIhRxQ
- Melbourne temperatures walkthrough — https://www.youtube.com/watch?v=OaWF9s-62hM

## Limitations

- Airbnb: the model describes the active, bookable market only (listings
  without a price are excluded); it has no information on photos, listing
  text quality, or demand shocks (events, seasons); high-end listings remain
  the hardest to predict.
- Melbourne: a purely statistical model on one station's daily minima; it
  cannot anticipate weather fronts or extremes beyond what past temperatures
  imply. The 13 winsorized heat values slightly understate the hottest days.
