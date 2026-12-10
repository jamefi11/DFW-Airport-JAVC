# DFW Airport Flight Explorer

An interactive Streamlit application and an analysis notebook for exploring flight delays, cancellations, and on-time performance at Dallas Fort Worth International Airport (DFW). The project uses monthly U.S. Bureau of Transportation Statistics (BTS) On-Time Performance data and includes saved models for estimating whether a flight will arrive at least 15 minutes late.

## Project contents

```text
app/app.py                       Streamlit application
data/processed/dfw/              Monthly BTS flight data in Parquet format
models/data.py                   Shared data loading and feature engineering
models/models.py                 Model training, evaluation, and prediction helpers
models/*.joblib                  Saved classifiers, metrics, and prediction lookups
notebooks/dfw_flight_report.ipynb Descriptive, inferential, and predictive report
scripts/train_models.py          Command-line model training script
requirements.txt                 Pinned Python dependencies
```

The included monthly data currently covers January 2017 through September 2026. The app and notebook discover available months from the data directory, so their date range follows the files present.

## Setup

Use Python compatible with the pinned dependencies in `requirements.txt`. From the project root, create and activate a virtual environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

By default, the project reads flight data from `data/processed/dfw/` and saved models from `models/`. To use different locations, set `DFW_DATA_DIR` and/or `DFW_MODELS_DIR` to the desired directories before starting the app or running scripts.

## Streamlit application

Start the application from the project root:

```bash
streamlit run app/app.py
```

The **DFW Flight Explorer** provides:

- **Explore** — filter flights by date range, airline, and direction; view traffic, delay, cancellation, route, and delay-cause summaries; download filtered rows as CSV.
- **Feature Lab** — compare the share of operated flights arriving 15 or more minutes late across selected flight and route characteristics.
- **Predict** — estimate late-arrival probabilities for user-entered flight details using the saved classifiers.
- **Models** — compare held-out test performance and feature importance for logistic regression, random forest, and gradient boosting.
- **Report** — review descriptive, inferential, and predictive analyses, including statistical tests and historical estimates.

The app expects monthly Parquet files in its data directory. Files should have names ending in `_YYYY_M.parquet` and contain the BTS flight fields used by the app. The included files are ready to use.

### Retraining the models

The saved model files are included in `models/`. To train them again using the available data:

```bash
python scripts/train_models.py
```

The script uses a time-based fit/validation/test split and writes updated classifiers, scores, and lookup data to the models directory. Run `python scripts/train_models.py --help` to see date-range and sample-size options.

## Analysis notebook

Open [`notebooks/dfw_flight_report.ipynb`](notebooks/dfw_flight_report.ipynb) from the project root in Jupyter or VS Code. Run the setup cell first, then run individual analysis cells or the entire notebook. The setup cell defaults to all available months and lets you change the date range, airlines, direction, and minimum route-flight count.

The notebook mirrors the app's Report tab and works through 20 questions:

- **Descriptive analysis** — flight volume and on-time performance over time; airline and route comparisons; delay distributions and causes; time-of-day, seasonal, severe-weather, taxi-out, and pandemic patterns.
- **Inferential analysis** — associations between traffic and delays, American Airlines' April 2026 schedule redesign, and delay propagation between flights on the same aircraft. The notebook also identifies aircraft age and passenger load factor as questions that require data not included here.
- **Predictive analysis** — late-arrival classification with saved models, historical delay-minute and cancellation estimates, an on-time-rate projection, and route reliability tiers.

To execute the notebook and export an HTML report from the project root:

```bash
python -m nbconvert --to html --execute --ExecutePreprocessor.timeout=600 notebooks/dfw_flight_report.ipynb
```

This writes `notebooks/dfw_flight_report.html`. Install the project requirements first if `nbconvert` or another dependency is unavailable.

## Interpretation notes

- Arrival-delay metrics exclude cancelled flights; cancellation rates include scheduled flights.
- The classifiers predict whether an operated flight arrives at least 15 minutes late. They do not predict cancellation or delay duration.
- Statistical associations should not be interpreted as proof of causation. Notebook estimates and projections describe patterns in the available historical data and are not guarantees.
- The analysis does not infer aircraft age or passenger load factor because the required aircraft-registry and passenger-capacity data are not included.
