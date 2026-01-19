# VWAP-Driven Trade Candidate Ranking with Machine Learning

## Overview

This project implements a decision-support machine learning system that ranks stocks by short-horizon directional bias and confidence, with the explicit goal of supporting VWAP-based trade execution.

Rather than predicting prices or returns, the model answers a more realistic and actionable question:

```
“Which stocks deserve my attention today for potential VWAP setups?”
```

The system is designed to filter aggressively, often returning only a small number of high-confidence candidates (sometimes none), which are then evaluated using a discretionary VWAP framework.

## Problem Framing

This is not a price-prediction model.

Financial markets are noisy, non-stationary, and sensitive to regime changes. Attempting to predict exact prices or percentage moves over short horizons is neither reliable nor necessary.

Instead, this project frames the problem as:

- Binary directional classification
- Short horizon (2 trading days)
- Ranking over prediction
- Human-in-the-loop execution

The model is used to rank candidates, not to trade autonomously.

## Target Definition

For each ticker and trading day t:

```
y = 1  if  Close(t + 2) > Close(t)
y = 0  otherwise
```

This formulation captures directional opportunity existence over a realistic swing window, without assuming knowledge of magnitude or timing.

## Data Sources

- Daily OHLCV (Open, High, Low, Close, Volume) data
- Historical price data downloaded from **Nasdaq** (CSV exports)
- Data is **not stored** in the repository (see Reproducibility section)

The system is designed to ingest and normalize real-world market data that may contain:

- currency symbols (`$`)
- thousand separators (`,`)
- missing or irregular values


## Feature Engineering

Features are computed using daily bars only (no intraday leakage).

### Price & Volatility

- 1d / 3d / 5d returns
- Rolling volatility (5d / 10d / 20d)
- Gap (open vs prior close)

### Volume

- Rolling volume z-score (20d)

### VWAP-Proxy Structure (Daily Approximation)

Since true intraday VWAP requires tick data, a VWAP proxy is constructed:

```
Typical Price = (High + Low + Close) / 3
VWAP Proxy    = rolling_sum(tp × volume) / rolling_sum(volume)
```

Derived features include:
- Distance to VWAP proxy (5 / 10 / 20)
- VWAP slope (short-term trend)
- Consecutive closes above/below VWAP
- VWAP reclaim flags

These features encode market structure, not just momentum.

## Model
- **Logistic Regression**
- Class-weighted to handle imbalance
- Trained using time-ordered splits (no shuffling)
- Probabilities calibrated using Isotonic Regression

Why Logistic Regression?
- Interpretable coefficients
- Stable with limited data
- Well-calibrated probabilities
- Appropriate baseline for ranking tasks

More complex models (e.g., gradient boosting) are intentionally deferred until dataset size justifies them.

## Evaluation Strategy

Traditional accuracy is not the primary metric.

### Primary Metrics
- **Precision@K** (K = 3, 5, 10)
    - Measures how often the top-ranked candidates move in the expected direction
- Evaluated on **out-of-sample test data**

### Secondary Analysis
- Confidence bucket analysis
- Calibration behavior
- Class balance inspection

This aligns evaluation with **actual usage**: only the top few candidates matter.

### Example Results (Representative)

On a 6-month dataset across 17 tickers:
- Dataset size: ~1,700 samples
- Positive rate: ~43%

#### Ranking Performance (Test, Calibrated):
- Precision@3 ≈ 1.00
- Precision@5 ≈ 0.80
- Precision@10 ≈ 0.70

Low-confidence predictions behave like noise; high-confidence predictions show meaningful lift.

This validates the system as a filtering and ranking tool, not a forecasting oracle.


## How the System Is Used Daily

**1. Score the universe**
- Generate a ranked roster with probabilities and confidence

**2. Select aggressively**
- Focus only on the top 1–3 high-confidence candidates
- Some days produce zero valid candidates (this is expected)

**3. Execute discretionarily**
- Apply a VWAP playbook:
  - VWAP reclaim
  - Hold above VWAP
  - Volume confirmation
- If VWAP structure does not confirm, no trade is taken

The model reduces search cost, not decision responsibility.

## Project Structure
```
vwap-roster-classifier/
├── src/                  # ingestion, features, training, scoring
├── data/
│   ├── raw/              # ignored (generated market data)
│   ├── raw_manual/       # ignored (CSV downloads)
│   ├── processed/        # generated outputs
│   └── features/         # training datasets
├── models/               # trained artifacts (ignored)
├── app/                  # Streamlit dashboard (optional)
├── README.md
├── requirements.txt
└── watchlist.txt
```

All volatile artifacts are excluded from version control.


## Reproducibility

This repository contains:
- All pipeline logic
- All feature definitions
- All training and evaluation code

It intentionally does **not** contain:
- Raw market data
- Downloaded CSVs
- Trained model binaries

To reproduce results:
- Obtain historical OHLCV data from a public source (e.g., Nasdaq)
- Place CSVs in data/raw_manual/

Run:

```
python -m src.ingest
python -m src.build_panel
python -m src.make_dataset
python -m src.train
python -m src.score
```


## Run the app

Run the following command from the repository root.

```bash
./run_app.sh vwap-roster-classifier/app/app.py
```


## Key Takeaways
- ML is used as decision support, not automation
- Ranking matters more than prediction
- Selectivity is a feature, not a bug
- Market structure (VWAP) is encoded explicitly
- Human judgment remains in the execution loop

## Disclaimer
This project is for research and educational purposes only.
It does not constitute financial advice or an automated trading system.