"""Baseline model: logistic regression, evaluated with leave-one-person-out."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

RESULTS_DIR = Path("results")

def make_model() -> Pipeline:
    """Logistic regression, after first putting all values on the same scale."""
    return make_pipeline(
        StandardScaler(), # puts everything on same scale 
        LogisticRegression(max_iter=5000), # the actual model
    )


def flatten(X: np.ndarray) -> np.ndarray:
    """Turn each stroke (100 time steps x 6 values) into one row of 600 numbers."""
    return X.reshape(len(X), -1)


def main() -> None:
    dataset = np.load("data/processed/strokes.npz")
    X, y, groups = flatten(dataset["X"]), dataset["y"], dataset["groups"]

    predictions = np.empty_like(y) #same form and type as y 
    # Each round: train on all players except one, test on the player that was left out
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups): # test_idx has positions of left out player, rest is train_idx
        test_person = groups[test_idx][0]

        model = make_model() # new model so nothing of previous round is reused
        model.fit(X[train_idx], y[train_idx]) # fit trains the pipeline
        predictions[test_idx] = model.predict(X[test_idx])

        accuracy = accuracy_score(y[test_idx], predictions[test_idx])
        print(f"Test on {test_person}: {accuracy:.0%}")

    print(f"Overall accuracy: {accuracy_score(y, predictions):.0%}")

    RESULTS_DIR.mkdir(exist_ok=True)

    # make and save the confusion matrix -> shows which mistakes were made
    ConfusionMatrixDisplay.from_predictions(y, predictions)
    plt.title("Logistic regression (leave-one-person-out)")
    plt.savefig(RESULTS_DIR / "confusion_baseline.png", dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved to {RESULTS_DIR / 'confusion_baseline.png'}")


if __name__ == "__main__":
    main()