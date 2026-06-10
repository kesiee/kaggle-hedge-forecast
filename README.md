# HEDGE Forecast — Multi-Horizon Time-Series Forecasting

Third iteration of a forecasting pipeline for a hedge-fund style competition with **per-(code, sub_code, sub_category) panels** and **multiple forecast horizons** per series. The strategy: a **per-horizon × per-sub_category LightGBM** ensemble with Fourier time features, lag features, one-hot categoricals, and horizon-specific target scaling.

## Strategy at a glance

```
raw panels (train.parquet, test.parquet)
  → sort + group-aware forward / back fill (limit=5 / limit=1)
  → median impute remainder
  → global QuantileTransformer on features → Normal(0,1)
  → per-horizon QuantileTransformer on target → Normal(0,1)
  → add Fourier "time clocks" (multi-period sinusoidal features)
  → add lag / rolling features
  → OHE the low-cardinality categoricals
  → per-(horizon × sub_category) LightGBM
  → invert quantile transform → submission
```

Metric is **Spearman correlation** of forecasts vs. realised target — so the pipeline optimises monotonic alignment rather than raw RMSE.

## Repository layout

```
hedge-forecast-3/
├── EDA.ipynb                              # Distributions, correlations, time clocks
├── directional_signal_exploration.ipynb   # Sign / direction-only signal analysis
├── hedge_forecast.ipynb                   # Final per-horizon LGBM pipeline
├── importance.csv                         # Aggregated LGBM feature importances
├── plots/
│   ├── boxplots/                          # Per-feature, per-sub_category boxplots
│   └── kde_distributions/                 # Per-feature KDE distributions
├── corr_decay.png                         # Auto-correlation decay by horizon
├── h_feat_corr.png                        # Feature → horizon target correlations
└── time_feature_visualization.png         # Fourier time-clock features
```

Raw `train.parquet` / `test.parquet` (≈ 900 MB) live in `ts-forecasting/` and are **gitignored** — fetch them from the competition source.

## Data setup

```
ts-forecasting/
├── train.parquet   # group + horizon panel with feature_* columns
└── test.parquet
```

Each row carries `code, sub_code, sub_category, horizon, ts_index, feature_*`, and (in train) a target column.

## Running

```bash
pip install pandas numpy pyarrow scikit-learn lightgbm scipy matplotlib seaborn jupyter
jupyter notebook hedge_forecast.ipynb
```

Notebooks were developed in order: **EDA → directional_signal_exploration → hedge_forecast**.

## Key design choices

- **Per-horizon target scaling.** Different horizons have wildly different target variances. Fitting a `QuantileTransformer` per horizon means every horizon contributes equally to the loss surface and the LGBM doesn't waste capacity on scale differences.
- **Group-aware fills.** `ffill(limit=5)` and `bfill(limit=1)` prevent carrying values across genuine series breaks.
- **Fourier time clocks** instead of raw `ts_index` give LGBM smooth periodic signals without exploding the leaf count.
- **Per-(horizon × sub_category) models.** Smaller, more specialised LGBMs were materially better than a single global model — different sub_categories had different active feature sets.

`importance.csv` ranks features by aggregate gain across all sub-models — useful for pruning the feature set on the next iteration.

## License

Personal Kaggle work — no warranty.
