from __future__ import annotations

import sys


def _tensorflow_import_error() -> RuntimeError:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return RuntimeError(
        "TensorFlow is not available in this environment. "
        f"This project requires Python 3.10 or 3.11 for training and prediction, but the active interpreter is Python {version}. "
        "Create the virtual environment with `python3.11 -m venv .venv` (or `python3.10`) and reinstall dependencies."
    )


def build_model(
    input_shape: tuple[int, int],
    lstm_units: list[int] | tuple[int, int] = (128, 64),
    dense_units: int = 32,
    dropout: float = 0.2,
    output_steps: int = 1,
) -> object:
    try:
        from tensorflow.keras import Input
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.models import Sequential
    except ModuleNotFoundError as exc:
        raise _tensorflow_import_error() from exc

    layers = [Input(shape=input_shape)]
    for i, units in enumerate(lstm_units):
        return_sequences = i < len(lstm_units) - 1
        layers.append(LSTM(units, return_sequences=return_sequences))
        layers.append(Dropout(dropout))
    layers.append(Dense(dense_units, activation="relu"))
    layers.append(Dense(output_steps))

    model = Sequential(layers)
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])
    return model
