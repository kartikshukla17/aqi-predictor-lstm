# 🌫️ Air Quality Index Prediction — Bengaluru
### End-to-End LSTM-Based Forecasting System

---

## 📌 Objective

Build an end-to-end deep learning system that predicts the **Air Quality Index (AQI)** for Bengaluru using historical pollutant data, time-series modeling with **LSTM**, and a live API + dashboard interface.

---

## 🧠 System Overview

```
Raw Pollutant Data → Cleaning → Feature Engineering → Sequence Building → LSTM Training → Model Export → API → Dashboard
```

AQI prediction is a **time-series regression problem** — the model learns temporal dependencies in pollutant readings to forecast future AQI values.

---

## 🏗️ Project Architecture

```
aqi-bengaluru/
│
├── data/
│   ├── raw/                        # Downloaded CSVs (CPCB, OpenAQ)
│   └── processed/
│       ├── cleaned.csv
│       └── sequences.npy
│
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb      # Cleaning & feature engineering
│   └── 03_training.ipynb           # LSTM model training
│
├── src/
│   ├── preprocess.py               # Data cleaning pipeline
│   ├── features.py                 # Feature engineering
│   ├── sequences.py                # Sliding window sequence builder
│   ├── model.py                    # LSTM architecture definition
│   ├── train.py                    # Training loop & callbacks
│   └── predict.py                  # Inference module
│
├── models/
│   ├── lstm_aqi.keras              # Trained Keras model (Keras 3 native format)
│   └── scaler.pkl                  # Bundle: scaler + column order + target index
│
├── api/
│   └── app.py                      # FastAPI backend
│
├── frontend/                       # Next.js dashboard (optional)
│
├── config.yaml                     # Hyperparameters & paths
└── requirements.txt
```

---

## ⚙️ Step 1: Environment Setup

```bash
pip install numpy pandas scikit-learn tensorflow keras fastapi uvicorn \
            joblib matplotlib seaborn requests python-dotenv pyyaml
```

> TensorFlow 2.x includes Keras. Use `tensorflow==2.13` for stability.

---

## 📂 Step 2: Data Sources

### Primary Sources for Bengaluru AQI Data

| Source             | Type              | URL / Access                          |
|--------------------|-------------------|---------------------------------------|
| **CPCB**           | Official India AQI| https://app.cpcbccr.com               |
| **OpenAQ**         | Open API          | https://api.openaq.org/v2/measurements|
| **Kaggle**         | Historical CSVs   | Search: "India AQI dataset"           |
| **IQAir**          | Real-time scraping| https://www.iqair.com/india/karnataka |

### Bengaluru Monitoring Stations (CPCB)

| Station                    | Zone         |
|----------------------------|--------------|
| BTM Layout                 | South        |
| Hebbal                     | North        |
| Jayanagar                  | South        |
| Bwssb Kadabesanahalli      | East         |
| Silk Board                 | SE           |

### Key Pollutant Columns

| Feature    | Description                         | Unit      |
|------------|-------------------------------------|-----------|
| `PM2.5`    | Fine particulate matter             | µg/m³     |
| `PM10`     | Coarse particulate matter           | µg/m³     |
| `NO2`      | Nitrogen dioxide                    | µg/m³     |
| `SO2`      | Sulfur dioxide                      | µg/m³     |
| `CO`       | Carbon monoxide                     | mg/m³     |
| `O3`       | Ozone                               | µg/m³     |
| `NH3`      | Ammonia                             | µg/m³     |
| `AQI`      | Target label (computed or provided) | index     |

---

## 🔬 Step 3: Exploratory Data Analysis (EDA)

**File:** `notebooks/01_eda.ipynb`

Tasks to perform:

- Plot AQI trends over time (daily, monthly, yearly)
- Identify seasonal patterns (Diwali spikes, monsoon dips)
- Correlation heatmap between pollutants
- Missing value heatmap (use `missingno`)
- Station-wise AQI comparison
- Distribution plots per pollutant

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/raw/bengaluru_aqi.csv", parse_dates=["date"])
df.set_index("date", inplace=True)

# AQI trend
df["AQI"].resample("M").mean().plot(figsize=(14, 4), title="Monthly Avg AQI — Bengaluru")
plt.tight_layout()
plt.show()

# Correlation
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Pollutant Correlation Matrix")
plt.show()
```

---

## 🧹 Step 4: Preprocessing

**File:** `src/preprocess.py`

### Tasks

- Parse and sort by datetime index
- Handle missing values
- Remove outliers (IQR method)
- Resample to uniform hourly/daily frequency

```python
import pandas as pd
import numpy as np

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    # Resample to daily frequency (numeric cols only — string/object cols are dropped)
    df = df.resample("D").mean(numeric_only=True)

    # Forward fill then backward fill short gaps
    df = df.ffill().bfill()

    # IQR outlier removal per column
    for col in df.columns:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

    return df
```

---

## 🏗️ Step 5: Feature Engineering

**File:** `src/features.py`

### Features to Add

| Feature              | Description                               |
|----------------------|-------------------------------------------|
| `day_of_week`        | 0–6, captures weekday traffic patterns    |
| `month`              | 1–12, captures seasonal variation         |
| `is_weekend`         | Binary flag                               |
| `rolling_mean_7d`    | 7-day rolling average of AQI              |
| `rolling_std_7d`     | 7-day rolling standard deviation          |
| `lag_1`, `lag_7`     | AQI value 1 day and 7 days ago            |
| `season`             | Encoded: summer / monsoon / winter / post-monsoon |

```python
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    df["rolling_mean_7d"] = df["AQI"].rolling(7).mean()
    df["rolling_std_7d"] = df["AQI"].rolling(7).std()

    df["lag_1"] = df["AQI"].shift(1)
    df["lag_7"] = df["AQI"].shift(7)

    # Bengaluru seasons
    season_map = {12: "winter", 1: "winter", 2: "winter",
                  3: "summer", 4: "summer", 5: "summer",
                  6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
                  10: "post_monsoon", 11: "post_monsoon"}
    df["season"] = df.index.month.map(season_map)
    df = pd.get_dummies(df, columns=["season"])

    df.dropna(inplace=True)
    return df
```

---

## 📐 Step 6: Sequence Building (Sliding Window)

**File:** `src/sequences.py`

LSTM requires input as 3D sequences: `(samples, timesteps, features)`

```
[Day 1 → Day 30]  →  Predict Day 31
[Day 2 → Day 31]  →  Predict Day 32
[Day 3 → Day 32]  →  Predict Day 33
        ...
```

> ⚠️ **Avoid look-ahead leakage:** split chronologically *before* fitting the scaler. Fit on train only, then transform val/test with the same scaler. Also persist the column order — at inference, inputs must match this exact order.

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

def build_sequences(df: pd.DataFrame, target: str = "AQI",
                    window: int = 30, train_frac: float = 0.8) -> tuple:
    # Chronological split BEFORE scaling to prevent leakage
    split = int(len(df) * train_frac)
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    test_scaled  = scaler.transform(test_df)

    # Persist scaler + feature order + target index for inference parity
    joblib.dump({
        "scaler": scaler,
        "columns": list(df.columns),
        "target_idx": df.columns.get_loc(target),
        "window": window,
    }, "models/scaler.pkl")

    def _windows(arr, target_idx):
        X, y = [], []
        for i in range(window, len(arr)):
            X.append(arr[i - window:i])
            y.append(arr[i, target_idx])
        return np.array(X), np.array(y)

    target_idx = df.columns.get_loc(target)
    X_train, y_train = _windows(train_scaled, target_idx)
    X_test,  y_test  = _windows(test_scaled,  target_idx)
    return X_train, y_train, X_test, y_test, scaler
```

> **Window size = 30 days** is a good starting point for daily AQI data. Tune as needed.

---

## 🧠 Step 7: LSTM Model Architecture

**File:** `src/model.py`

### Architecture

```
Input (30 timesteps × N features)
        ↓
LSTM Layer 1  [128 units, return_sequences=True]
        ↓
Dropout (0.2)
        ↓
LSTM Layer 2  [64 units, return_sequences=False]
        ↓
Dropout (0.2)
        ↓
Dense Layer   [32 units, ReLU]
        ↓
Output Layer  [1 unit] → Predicted AQI
```

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def build_model(input_shape: tuple) -> Sequential:
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    return model
```

---

## 🏋️ Step 8: Training

**File:** `src/train.py`

```python
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ModelCheckpoint("models/lstm_aqi.keras", save_best_only=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)
]

# Time-series: use the last 20% of the training array as validation,
# and disable batch shuffling so temporal order is preserved within epochs.
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    shuffle=False,
    callbacks=callbacks,
    verbose=1
)
```

### Training Configuration

| Hyperparameter   | Value          |
|------------------|----------------|
| Optimizer        | Adam           |
| Loss Function    | MSE            |
| Batch Size       | 32             |
| Max Epochs       | 100            |
| Early Stopping   | Patience = 10  |
| Window Size      | 30 days        |
| Train/Val/Test   | 70 / 15 / 15 (chronological, no shuffle) |

---

## 📊 Step 9: Evaluation

**File:** `notebooks/03_training.ipynb`

### Metrics

| Metric | Description                         |
|--------|-------------------------------------|
| RMSE   | Root Mean Squared Error             |
| MAE    | Mean Absolute Error                 |
| R²     | Coefficient of determination        |
| MAPE   | Mean Absolute Percentage Error      |

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Inverse transform predictions
y_pred_inv = scaler.inverse_transform(...)  # reconstruct original scale
y_test_inv = scaler.inverse_transform(...)

rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
mae  = mean_absolute_error(y_test_inv, y_pred_inv)
r2   = r2_score(y_test_inv, y_pred_inv)

print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.4f}")
```

### Visualization

```python
plt.figure(figsize=(14, 5))
plt.plot(y_test_inv, label="Actual AQI", color="steelblue")
plt.plot(y_pred_inv, label="Predicted AQI", color="tomato", linestyle="--")
plt.title("AQI Prediction vs Actual — Bengaluru")
plt.xlabel("Days")
plt.ylabel("AQI")
plt.legend()
plt.tight_layout()
plt.show()
```

---

## 💾 Step 10: Save Model & Artifacts

```python
# Save LSTM model in Keras 3 native format
model.save("models/lstm_aqi.keras")

# Save scaler bundle (critical for inverse transform at inference)
# Bundle includes column order + target index so predict.py can't drift.
import joblib
joblib.dump({
    "scaler": scaler,
    "columns": list(df.columns),
    "target_idx": df.columns.get_loc("AQI"),
    "window": 30,
}, "models/scaler.pkl")
```

> **Always save the scaler alongside the model.** Without it, predictions cannot be converted back to real AQI values.

---

## 🔮 Step 11: Prediction Module

**File:** `src/predict.py`

```python
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

model  = load_model("models/lstm_aqi.keras")
bundle = joblib.load("models/scaler.pkl")
scaler, COLUMNS, TARGET_IDX, WINDOW = (
    bundle["scaler"], bundle["columns"], bundle["target_idx"], bundle["window"]
)

def predict_aqi(recent_data: pd.DataFrame) -> dict:
    """
    recent_data: DataFrame with the last `WINDOW` days of features.
    Must contain exactly the training columns — reordered to match.
    """
    if list(recent_data.columns) != COLUMNS:
        recent_data = recent_data.reindex(columns=COLUMNS)
    if len(recent_data) != WINDOW:
        raise ValueError(f"Expected {WINDOW} rows, got {len(recent_data)}")

    scaled = scaler.transform(recent_data.values)
    X = scaled.reshape(1, WINDOW, -1)
    pred_scaled = model.predict(X, verbose=0)

    # Inverse transform: place prediction at the correct target index
    dummy = np.zeros((1, scaler.n_features_in_))
    dummy[0, TARGET_IDX] = pred_scaled[0][0]
    aqi_value = scaler.inverse_transform(dummy)[0, TARGET_IDX]

    return {
        "predicted_aqi": round(float(aqi_value), 2),
        "category": classify_aqi(aqi_value)
    }

def classify_aqi(value: float) -> str:
    if value <= 50:   return "Good"
    if value <= 100:  return "Satisfactory"
    if value <= 200:  return "Moderate"
    if value <= 300:  return "Poor"
    if value <= 400:  return "Very Poor"
    return "Severe"
```

### AQI Category Reference (India Standard)

| AQI Range | Category      | Health Impact                          |
|-----------|---------------|----------------------------------------|
| 0 – 50    | Good          | Minimal impact                         |
| 51 – 100  | Satisfactory  | Minor breathing discomfort             |
| 101 – 200 | Moderate      | Discomfort to sensitive groups         |
| 201 – 300 | Poor          | Breathing discomfort to most           |
| 301 – 400 | Very Poor     | Respiratory illness on prolonged exposure |
| 401 – 500 | Severe        | Affects healthy people, serious risk   |

---

## 🌐 Step 12: API Layer (FastAPI)

**File:** `api/app.py`

### Endpoints

| Method | Endpoint         | Description                        |
|--------|------------------|------------------------------------|
| GET    | `/health`        | API health check                   |
| POST   | `/predict`       | Predict AQI from recent data       |
| GET    | `/history`       | Fetch recent stored predictions    |

### Sample Implementation

```python
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from src.predict import predict_aqi

app = FastAPI(title="AQI Bengaluru API", version="1.0")

class AQIRequest(BaseModel):
    data: list[list[float]]   # Shape: (30, n_features)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: AQIRequest):
    recent = np.array(req.data)
    result = predict_aqi(recent)
    return result
```

### Sample Request & Response

```json
// POST /predict
{
  "data": [[120.3, 45.1, 22.4, ...], ...]   // 30 rows × N features
}

// Response
{
  "predicted_aqi": 187.43,
  "category": "Moderate"
}
```

---

## 🎨 Step 13: Frontend Dashboard (Optional)

**Tech:** Next.js + Tailwind CSS + Recharts

### Features

| Feature                   | Implementation                     |
|---------------------------|------------------------------------|
| Live AQI prediction card  | Call `/predict` endpoint           |
| AQI trend chart           | Recharts LineChart                 |
| Station selector          | Dropdown → filter by zone          |
| Color-coded AQI badge     | Green → Red based on category      |
| 7-day forecast view       | Rolling predictions displayed      |
| Bengaluru map overlay     | Leaflet.js with station markers    |

---

## 🚀 Step 14: Advanced Improvements

### 1. Multi-Step Forecasting
Instead of predicting 1 day, predict the next 7 days:
- Use `TimeDistributed(Dense(1))` output layer
- Target becomes a vector of 7 AQI values

### 2. Encoder-Decoder LSTM
For longer forecast horizons (30 days):
- Encoder reads the input sequence
- Decoder generates the forecast sequence

### 3. Attention Mechanism
- Add Bahdanau Attention over LSTM hidden states
- Helps the model focus on the most relevant past timesteps

### 4. External Features
Incorporate additional signals:

| Feature              | Source                    |
|----------------------|---------------------------|
| Weather (temp, wind) | OpenWeatherMap API        |
| Rainfall             | IMD data                  |
| Traffic density      | Google Maps API           |
| Festival calendar    | Hardcoded Bengaluru events|
| Industrial activity  | KSPCB reports             |

### 5. Anomaly Detection
- Flag sudden AQI spikes (Diwali, crop burning)
- Use Z-score or Isolation Forest on residuals

### 6. Hyperparameter Tuning
Use Keras Tuner or Optuna to tune:
- `units` per LSTM layer
- `dropout` rate
- `window_size`
- `batch_size`
- `learning_rate`

---

## ⚠️ Known Challenges

| Challenge                  | Description                                             |
|----------------------------|---------------------------------------------------------|
| Missing station data       | CPCB sensors go offline frequently                      |
| Non-stationarity           | AQI distribution shifts across years                    |
| Event spikes               | Diwali, New Year cause sharp anomalies                  |
| Multicollinearity          | PM2.5, PM10, and CO are highly correlated               |
| Sensor calibration drift   | Same station reports inconsistent values over time      |
| Data granularity           | Hourly data is sparse; daily aggregation loses detail   |

---

## 🧪 Testing Strategy

- **Train/Val/Test split:** 70 / 15 / 15 (time-ordered, no shuffling)
- **Walk-forward validation:** Re-train periodically on expanding window
- **Backtesting:** Evaluate on Diwali weeks specifically
- **Metrics per season:** Report RMSE separately for monsoon vs. summer

---

## 📦 Deployment

| Component  | Platform           | Notes                                     |
|------------|--------------------|-------------------------------------------|
| Backend    | Render / Railway   | Use Docker for model + API packaging      |
| Frontend   | Vercel             | Next.js auto-deploy via GitHub            |
| Model file | Bundled in API     | `lstm_aqi.keras` + `scaler.pkl` in container|
| Database   | Supabase (free)    | Store predictions + historical queries    |
| Scheduler  | GitHub Actions / Cron | Retrain model monthly with new data   |

### Docker Setup (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 🎯 Final Data Flow

```
CPCB / OpenAQ Data
        ↓
  Daily CSV Ingestion
        ↓
  Cleaning & Feature Engineering
        ↓
  Sliding Window (30 days)
        ↓
  LSTM Model (lstm_aqi.keras)
        ↓
  Inverse Scaled Prediction
        ↓
  FastAPI → JSON Response
        ↓
  Next.js Dashboard
        ↓
  User Sees: AQI Value + Category + Trend Chart
```

---

## 🔥 Summary

You are building three interconnected layers:

| Layer      | Component                           |
|------------|-------------------------------------|
| ML System  | LSTM time-series regression model   |
| API        | FastAPI serving predictions         |
| Frontend   | Dashboard with AQI trends and maps  |

**Full pipeline:**

```
Raw Data → Preprocessing → Feature Engineering → Sequences → LSTM → API → UI
```

---

## 🧠 Future Scope

- **City-wide AQI map** — interpolate predictions across all Bengaluru zones
- **SMS / push alerts** — notify users when AQI crosses Poor threshold
- **What-if simulator** — "What if traffic drops 30%? Predict AQI impact"
- **Federated model** — train across Indian cities without sharing raw data
- **Carbon footprint dashboard** — correlate AQI with emission estimates
- **Integration with BBMP / KSPCB** — contribute predictions back to civic bodies