"""Recognise the strokes in a new phyphox recording with the saved model."""

from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.load import read_sensor_data
from src.segment import HALF_WINDOW, cut_strokes, find_strokes
from src.train_baseline import flatten
from src.train_final import MODEL_PATH


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load the trained model from disk."""
    return joblib.load(path)


def predict_recording(model: Pipeline, zip_file: str | Path | BinaryIO) -> dict[str, Any]:
    """
    Recognise all strokes in one phyphox recording.

    Returns a dict with, per stroke, the time, the stroke type and the confidence,
    plus the profile: which share of the strokes is each stroke type.
    """
    times, data = read_sensor_data(zip_file)
    peaks = find_strokes(data)
    # Keep the same peaks as cut_strokes (strokes at the edges are dropped)
    valid_peaks = []
    for p in peaks:
        if p - HALF_WINDOW >= 0 and p + HALF_WINDOW <= len(data):
            valid_peaks.append(p)
    peaks = valid_peaks
    strokes = cut_strokes(data, peaks)

    if not strokes:
        return {"n_strokes": 0, "strokes": [], "profile": {}}

    X = flatten(np.array(strokes))
    labels = model.predict(X)
    confidences = model.predict_proba(X).max(axis=1)   # probability of the predicted type

    counts = Counter(labels)
    return {
        "n_strokes": len(labels),
        "strokes": [
            {"time_s": round(float(times[p]), 1), "stroke": str(label), "confidence": round(float(c), 2)}
            for p, label, c in zip(peaks, labels, confidences)
        ],
        # Convert numpy types to plain Python types so the result can be sent as JSON
        "profile": {str(k): round(v / len(labels), 2) for k, v in sorted(counts.items())},
    }