"""1D-CNN in PyTorch, evaluated with leave-one-person-out (same setup as the baseline)."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

RESULTS_DIR = Path("results")
SEED = 42
EPOCHS = 150 # how many times the model sees all training strokes
BATCH_SIZE = 16 # how many strokes per training step
LEARNING_RATE = 1e-3 # how big the steps of the optimizer are
MAX_SHIFT = 5 # augmentation: shift a stroke by at most 5 samples (0.05 s)
NOISE_STD = 0.05 # augmentation: how much random noise to add


class StrokeCNN(nn.Module):
    """Small 1D-CNN: 6 sensor channels in, one score per stroke type out."""

    def __init__(self, n_channels: int = 6, n_classes: int = 3) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            # Layer 1: 16 filters, each learns to recognise a short pattern (5 samples)
            nn.Conv1d(n_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2), # 100 -> 50 time steps
            # Layer 2: 32 filters that combine the patterns of layer 1
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), # per filter: average over time
            nn.Flatten(), # -> 32 numbers per stroke
            nn.Dropout(0.3), # against overfitting
            nn.Linear(32, n_classes), # -> one score per stroke type
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Return a slightly changed version of the strokes: shifted a bit in time plus noise."""
    shift = int(torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (1,)))
    x = torch.roll(x, shifts=shift, dims=2)
    return x + NOISE_STD * torch.randn_like(x)


def train_model(X_train: torch.Tensor, y_train: torch.Tensor, n_classes: int) -> StrokeCNN:
    """Train a new CNN on the given strokes and return it."""
    model = StrokeCNN(n_channels=X_train.shape[1], n_classes=n_classes)
    loss_fn = nn.CrossEntropyLoss() # measures how wrong the predictions are
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) # this changes the weights
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True) # this splits the data in groups

    model.train()
    for _ in range(EPOCHS):
        for x_batch, y_batch in loader:
            x_batch = augment(x_batch)
            optimizer.zero_grad() # clear the previous gradients
            loss = loss_fn(model(x_batch), y_batch) # how wrong are the predictions?, model(x_batch) automatically calls function forward
            loss.backward() # in which direction should each weight change to minimise the loss?
            optimizer.step() # change the weights a small step (in that direction)
    return model


def predict(model: StrokeCNN, X: torch.Tensor) -> torch.Tensor:
    """Return the predicted class number for each stroke."""
    model.eval() # turn dropout off
    with torch.no_grad(): # no training, only predicting
        return model(X).argmax(dim=1)


def main() -> None:
    torch.manual_seed(SEED)

    dataset = np.load("data/processed/strokes.npz")
    # PyTorch expects (strokes, channels, time) instead of (strokes, time, channels)
    X = dataset["X"].transpose(0, 2, 1).astype(np.float32)
    groups = dataset["groups"]

    class_names = np.array(["backhand", "forehand", "service"]) # Position 0 is backhand, 1 forehand, 2 service.
    # Text label -> number
    label_to_number = {name: number for number, name in enumerate(class_names)} # {"backhand": 0, "forehand": 1, "service": 2}
    y = np.array([label_to_number[label] for label in dataset["y"]])

    predictions = np.empty_like(y)
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        test_person = groups[test_idx][0]

        # Standardise per sensor channel, computed on the training players only
        mean = X[train_idx].mean(axis=(0, 2), keepdims=True)
        std = X[train_idx].std(axis=(0, 2), keepdims=True)
        X_train = torch.from_numpy((X[train_idx] - mean) / std)
        X_test = torch.from_numpy((X[test_idx] - mean) / std)

        model = train_model(X_train, torch.from_numpy(y[train_idx]), n_classes=len(class_names))
        predictions[test_idx] = predict(model, X_test).numpy()

        accuracy = accuracy_score(y[test_idx], predictions[test_idx])
        print(f"Test on {test_person}: {accuracy:.0%}")

    print(f"Overall accuracy: {accuracy_score(y, predictions):.0%}")

    # Confusion matrix with the stroke names instead of the numbers 0, 1, 2
    RESULTS_DIR.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(class_names[y], class_names[predictions])
    plt.title("1D-CNN (leave-one-person-out)")
    plt.savefig(RESULTS_DIR / "confusion_cnn.png", dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved to {RESULTS_DIR / 'confusion_cnn.png'}")


if __name__ == "__main__":
    main()