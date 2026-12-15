"""API that recognises tennis strokes in an uploaded phyphox recording."""

import zipfile
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.predict import load_model, predict_recording

app = FastAPI(
    title="Tennis Stroke Classifier",
    description="Recognises forehand, backhand and serve in a phyphox recording.",
)
model = load_model()  # load once at startup, not on every request


@app.get("/health")
def health() -> dict[str, str]:
    """Check whether the API is running."""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a phyphox zip and get the recognised strokes back."""
    try:
        return predict_recording(model, file.file)
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="This is not a valid phyphox zip with accelerometer and gyroscope data.",
        ) from error