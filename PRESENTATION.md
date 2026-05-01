# AQI Predictor — Bengaluru
### LSTM-based Air Quality Index Forecasting System

A presentation-ready summary of the project. Each top-level section maps to one slide.

---

## Slide 1 — Title

**Air Quality Index Prediction for Bengaluru using LSTM Neural Networks**

- End-to-end ML system: data ingestion → feature engineering → LSTM training → REST API → web dashboard
- Forecasts daily AQI for the next 1–7 days
- Built around the CPCB (India) National Air Quality Index standard

---

## Slide 2 — Problem Statement

- Air pollution is a major public-health problem in Indian cities; Bengaluru routinely sees AQI in the **Moderate to Poor** range.
- Citizens, schools and outdoor workers need **forward-looking AQI** information, not just today's value.
- **Goal:** Predict the next day's (and up to 7-day) AQI for Bengaluru from past pollutant + AQI history.

**Why this is hard**
- AQI is non-linear, seasonal, and depends on multiple correlated pollutants.
- Sensors have gaps, outliers, and station-to-station variation.
- Patterns repeat at daily / weekly / seasonal scales.

---

## Slide 3 — Dataset

| Source | Purpose | Coverage |
|---|---|---|
| Kaggle: *Air Quality Data in India* (`city_day.csv`) | Historical training data | 2015 → 2020 |
| OpenAQ v3 API | Recent + ongoing daily data | 2020 → today |

- **Final cleaned dataset:** ~2,879 daily rows, **2015-10-31 → 2026-05-01**
- **Features per row:** date, PM2.5, PM10, NO2, SO2, CO, O3, NH3, AQI
- Stored at `data/raw/bengaluru_aqi.csv`, cleaned to `data/processed/cleaned.csv`

---

## Slide 4 — Data Pipeline

```
Kaggle CSV / OpenAQ v3 API
        │
        ▼
   src/ingest_*.py     →  data/raw/bengaluru_aqi.csv
        │
        ▼
   src/preprocess.py   →  data/processed/cleaned.csv
        │
        ▼
   src/features.py     (calendar, lag, rolling, season features)
        │
        ▼
   src/sequences.py    (sliding windows, MinMax scaling, train/val/test split)
        │
        ▼
   src/model.py        (LSTM)
        │
        ▼
   src/train.py        →  models/lstm_aqi.keras + models/scaler.pkl
        │
        ▼
   api/app.py (FastAPI) ←→ frontend/ (Next.js dashboard)
```

---

## Slide 5 — APIs & Data Sources Used

**External data APIs**
- **OpenAQ v3 API** (`https://api.openaq.org/v3`) — fetches daily measurements per sensor for live Bengaluru stations. Auth via `X-API-Key` header (`OPENAQ_API_KEY` in `.env`).
  - Endpoints used: `/locations`, `/sensors/{id}/measurements/daily`
  - Skips stations stale > 7 days; averages across stations per (date, parameter).
  - Unit fix: OpenAQ reports CO in µg/m³ → converted to mg/m³ for CPCB AQI.
- **Kaggle** *Air Quality Data in India* — one-shot historical bootstrap.

**AQI calculation**
- **CPCB India National AQI** (Sept 2014 standard), implemented in `src/aqi_calc.py`.
- Piecewise-linear sub-index for each pollutant; overall AQI = **max sub-index**.
- Validity rule: needs PM2.5 or PM10 + ≥ 2 other pollutants.

**Project's own REST API (FastAPI)** — `api/app.py`
| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/schema` | Returns expected feature columns + window size |
| POST | `/predict` | Predicts next-day AQI from a posted feature window |
| GET | `/predict/latest` | Predicts next day from server-side latest data |
| GET | `/history?days=N` | Last N days of actual AQI |
| GET | `/forecast?days=N` | Iterative N-day forward forecast |

---

## Slide 6 — Preprocessing

Implemented in `src/preprocess.py`.

1. Parse dates, sort, **drop duplicate dates**.
2. **Drop sparse columns**: any column with > 50 % missing in the most recent 365 rows is dropped (avoids deploy-time feature mismatch).
3. **Reindex to a complete daily frequency.**
4. **Forward / backward fill only short gaps** (≤ 7 days). Longer outage rows are dropped — prevents the model from learning stale, copied values from multi-month sensor outages.
5. **IQR outlier clipping** per column (Q1 − 1.5 × IQR, Q3 + 1.5 × IQR).

---

## Slide 7 — Feature Engineering

Implemented in `src/features.py`. Augments raw pollutant columns with:

- **Calendar features:** `day_of_week`, `month`, `is_weekend`
- **Temporal context features (target leakage avoided via shift / rolling on past values):**
  - `rolling_mean_7d`, `rolling_std_7d` of AQI
  - `lag_1`, `lag_7` of AQI
- **Season one-hot** (Indian seasons): `season_winter`, `season_summer`, `season_monsoon`, `season_post_monsoon`

Why these features matter for AQI:
- Weekly traffic patterns → `day_of_week`, `is_weekend`
- Strong monsoon / winter inversion effects in Bengaluru → season dummies
- AQI is highly autocorrelated → lags + rolling stats give the model immediate momentum signal

---

## Slide 8 — Sequence Construction

Implemented in `src/sequences.py`.

- **Sliding window** of `window = 30` days × `n_features` per sample.
- **Forecast horizon** is configurable: `output_steps = 1` (next-day) or up to 7 (multi-step).
- **Chronological split — no shuffling:**
  - Train: 70 %
  - Validation: 15 %
  - Test: 15 %
- **Scaler:** `MinMaxScaler` fit on **training data only**, then applied to val/test (prevents test-set leakage).
- **Gap-aware windowing:** windows that span date gaps > 1 day are skipped, so the model never sees a "window" stitched across a sensor outage.

---

## Slide 9 — Why LSTM?

**The data is a multivariate time series with long, repeating patterns.**

| Approach | Why not used |
|---|---|
| **Linear / Multiple Regression** | Cannot model non-linear interactions between pollutants; ignores temporal order entirely. |
| **ARIMA / SARIMA** | Univariate by design; struggles with multiple exogenous pollutant features and non-linear seasonality. |
| **Random Forest / XGBoost (tabular)** | Treat each row as i.i.d.; have to manually craft long lag features. They lose ordering and can't naturally exploit a 30-day sequential context. |
| **Vanilla RNN** | Suffers from vanishing-gradient — fails on long (30-day) windows. |
| **Plain CNN (1D)** | Captures local patterns but no long-range memory; weaker on weekly/seasonal cycles. |
| **Transformer** | Powerful but data-hungry; with only ~2,800 daily samples it overfits and is overkill. |

**Why LSTM is the right fit**
- Designed for sequence modelling with **gated memory** (forget / input / output gates) → handles long temporal dependencies (weekly, seasonal).
- Handles **multivariate inputs** natively (all 7 pollutants + engineered features in one tensor).
- Robust on **moderate-sized** datasets — fits well with ~2,800 daily samples.
- Captures **non-linear** relationships between pollutants and AQI.

---

## Slide 10 — Model Architecture

Defined in `src/model.py`, configured in `config.yaml`.

```
Input: (window=30, n_features≈18)
   │
   ├─ LSTM(128, return_sequences=True)
   ├─ Dropout(0.2)
   ├─ LSTM(64,  return_sequences=False)
   ├─ Dropout(0.2)
   ├─ Dense(32, activation='relu')
   └─ Dense(output_steps)        # 1 for next-day, up to 7 for multi-step
```

- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE)
- **Metric:** Mean Absolute Error (MAE)
- **Framework:** TensorFlow / Keras 2.15 (Python 3.10 / 3.11)
- **Saved artifacts:** `models/lstm_aqi.keras` (~540 KB), `models/scaler.pkl`

**Why these choices**
- Stacked LSTM (128 → 64) lets the first layer extract local patterns and the second compress them into a global representation.
- Dropout 0.2 between LSTMs reduces overfitting on a small dataset.
- Adam + MSE — standard, robust regression setup.

---

## Slide 11 — Training Procedure

Implemented in `src/train.py`. From `config.yaml`:

| Hyperparameter | Value |
|---|---|
| Window length | 30 days |
| Forecast horizon | 7 days |
| Batch size | 32 |
| Epochs (max) | 100 |
| Train / Val / Test | 70 / 15 / 15 % chronological |
| Random seed | 42 (Python, NumPy, TensorFlow + op determinism) |

**Callbacks**
- **EarlyStopping** — `monitor=val_loss`, `patience=10`, `restore_best_weights=True` (stops when validation loss plateaus).
- **ModelCheckpoint** — saves best model only.
- **ReduceLROnPlateau** — `factor=0.5`, `patience=5`, `min_lr=1e-6` (anneals learning rate when val loss stalls).

**Important:** `shuffle=False` during fit — preserves chronological order across batches.

---

## Slide 12 — Evaluation

Implemented in `src/evaluate.py`. Run on the held-out **test split (15 %)**.

**Metrics computed**
- **RMSE** — Root Mean Squared Error (penalises large misses)
- **MAE** — Mean Absolute Error (interpretable in AQI units)
- **R²** — variance explained
- **MAPE** — Mean Absolute Percent Error
- Reported **overall** and **per-season** (winter / summer / monsoon / post-monsoon)

**Artifacts produced**
- `reports/test_predictions.csv` — per-day actual / predicted / residual / season (≈ 401 test days)
- `reports/predictions_vs_actual.png` — line plot, predicted vs. actual AQI
- `reports/residuals.png` — residual time series (sanity check for bias / drift)

Inverse-transform: predictions are produced in scaled space and inverted back to AQI space using the persisted `MinMaxScaler` before metric computation.

---

## Slide 13 — Multi-day Forecast

Two modes are supported.

**(a) Native multi-step head** — `forecast_horizon: 7` in `config.yaml`. The Dense head outputs all 7 days in one shot. Used when the model is trained with `output_steps > 1`.

**(b) Iterative rollout** — `GET /forecast?days=N` in `api/app.py`. The next-day prediction is appended as a synthetic row, lag/rolling/season features are recomputed, and the model is called again. Pollutants are held at their last observed values. Accuracy degrades with horizon — day 7 is treated as a guide, not gospel.

---

## Slide 14 — System Architecture

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ OpenAQ v3 API    │───▶│ src/ingest_*     │───▶│ data/raw + clean │
└──────────────────┘    └──────────────────┘    └────────┬─────────┘
                                                          │
                                                          ▼
                                                 ┌──────────────────┐
                                                 │ src/train.py     │
                                                 │  → LSTM + scaler │
                                                 └────────┬─────────┘
                                                          │
                                                          ▼
                          ┌─────────────────────────────────────────┐
                          │ FastAPI service  (api/app.py)           │
                          │  /predict  /forecast  /history  /schema │
                          └────────┬────────────────────────────────┘
                                   │ JSON
                                   ▼
                          ┌─────────────────────────┐
                          │ Next.js dashboard       │
                          │  (frontend/ — React,    │
                          │   Recharts, Leaflet)    │
                          └─────────────────────────┘
```

---

## Slide 15 — Tech Stack

**Backend / ML**
- Python 3.10/3.11
- TensorFlow / Keras 2.15 (LSTM)
- scikit-learn (MinMaxScaler, metrics)
- pandas, NumPy
- FastAPI + Uvicorn (REST API)
- joblib (artifact persistence)
- pytest (tests)

**Frontend**
- Next.js 14 + React 18 + TypeScript
- Tailwind CSS
- Recharts (trend & forecast charts)
- React-Leaflet (station map)

**Infra / Tooling**
- Docker (`Dockerfile`)
- `python-dotenv` for secrets (OpenAQ API key)
- YAML-driven config (`config.yaml`)

---

## Slide 16 — Output Categories (CPCB)

Predictions are mapped to a category in `src/predict.py::classify_aqi`:

| AQI range | Category    |
|-----------|-------------|
| 0 – 50    | Good        |
| 51 – 100  | Satisfactory|
| 101 – 200 | Moderate    |
| 201 – 300 | Poor        |
| 301 – 400 | Very Poor   |
| 401 +     | Severe      |

Both the API and the dashboard surface this category alongside the numeric value.

---

## Slide 17 — Key Engineering Decisions

- **Chronological split** (no shuffle) — required for honest time-series evaluation.
- **Fit scaler on train only** — prevents leakage from val/test.
- **Gap-aware windowing** — never builds a 30-day window across sensor outages.
- **Drop persistently-sparse columns** — prevents deploy-time feature mismatch.
- **Forward-fill only short gaps** — refuses to fabricate data across long outages.
- **Reproducibility** — Python / NumPy / TF seeds + op determinism flag.
- **Persisted bundle** — model, scaler, column order, window, target index are all saved together in `models/scaler.pkl`, so inference can never silently mis-align features.

---

## Slide 18 — Limitations & Future Work

**Limitations**
- Single city (Bengaluru). Model + scaler are city-specific.
- Multi-day forecast accuracy degrades after ~3 days.
- No external drivers (weather, traffic, holidays) yet.
- Iterative forecast holds pollutants flat at their last observed value.

**Future work**
- Add weather features (temperature, humidity, wind, rainfall).
- Train a multi-city model with city embedding.
- Try a small Transformer / Temporal Fusion Transformer once dataset grows.
- Quantile / probabilistic forecasts (uncertainty bands).
- Continuous training: nightly OpenAQ pull → re-train trigger.

---

## Slide 19 — Summary

- Built an **end-to-end LSTM forecasting system** for Bengaluru AQI, from CPCB-correct data ingestion to a production-style FastAPI + Next.js stack.
- Chose **LSTM** over ARIMA, tree models, and Transformers because it is the best fit for **multivariate, moderately-sized, long-range** daily time series.
- Engineered the pipeline for **honest evaluation** (chronological split, train-only scaler, gap-aware windows) and **safe inference** (persisted feature schema).
- Exposes single-day and multi-day forecasts via REST, visualised in a real-time dashboard.

---

## Appendix — Key Files

| File | Purpose |
|---|---|
| `config.yaml` | Hyperparameters & paths |
| `src/ingest_kaggle.py` | One-shot historical import |
| `src/ingest_openaq.py` | Live OpenAQ v3 ingestion + CPCB AQI compute |
| `src/aqi_calc.py` | CPCB AQI piecewise-linear sub-index calculation |
| `src/preprocess.py` | Cleaning, gap handling, outlier clipping |
| `src/features.py` | Calendar / lag / rolling / season features |
| `src/sequences.py` | Sliding windows + train/val/test split + scaler |
| `src/model.py` | LSTM model definition |
| `src/train.py` | Training loop + callbacks |
| `src/evaluate.py` | Metrics, plots, per-season breakdown |
| `src/predict.py` | Inference + AQI category mapping |
| `api/app.py` | FastAPI service |
| `frontend/` | Next.js dashboard |
| `models/lstm_aqi.keras` | Trained model (~540 KB) |
| `models/scaler.pkl` | Scaler + feature schema bundle |
| `reports/` | Evaluation plots and CSV |
