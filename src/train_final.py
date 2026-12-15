"""Train the final model on all players and save it for the API."""

from pathlib import Path

import joblib
import numpy as np

from src.train_baseline import flatten, make_model

MODEL_PATH = Path("models/stroke_model.joblib")


def main() -> None:
    dataset = np.load("data/processed/strokes.npz")
    X, y = flatten(dataset["X"]), dataset["y"]

    # One model trained on ALL players: this is the model the API uses
    model = make_model()
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model trained on {len(X)} strokes and saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()