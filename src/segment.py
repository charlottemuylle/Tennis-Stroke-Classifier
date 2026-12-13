"""Turn long recordings into separate, labelled strokes that a model can learn from."""
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from src.load import load_recording

SAMPLE_RATE = 100 # samples per second
HALF_WINDOW = 50 # 50 samples = 0.5 s before and 0.5 s after the peak
MIN_HEIGHT = 15 # a stroke has an acceleration of at least 15 m/s²
MIN_GAP_SECONDS = 3 # at least 3 s between two strokes (a serve has 2 peaks)

def find_strokes(data: np.ndarray) -> np.ndarray:
    """Find the moments when a stroke happens: the peaks in the total acceleration."""
    # Total acceleration per sample: the length of the vector (acc x, acc y, acc z)
    acceleration = np.linalg.norm(data[:, :3], axis=1)
    peaks, _ = find_peaks(acceleration, height=MIN_HEIGHT, distance=MIN_GAP_SECONDS * SAMPLE_RATE, )
    return peaks


def cut_strokes(data: np.ndarray, peaks: np.ndarray) -> list[np.ndarray]:
    """Cut out a window of 1 second around each peak."""
    strokes = []
    for peak in peaks:
        start = peak - HALF_WINDOW
        end = peak + HALF_WINDOW
        # Skip strokes too close to the start or end of the recording to fit a full window
        if start >= 0 and end <= len(data):
            strokes.append(data[start:end])
    return strokes


def build_dataset(raw_dir: str | Path = "data/raw") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read all recordings and return X (strokes), y (stroke types) and groups (players)."""
    X, y, groups = [], [], []
    for path in sorted(Path(raw_dir).glob("*.zip")):
        _, data, person, stroke = load_recording(path)
        strokes = cut_strokes(data, find_strokes(data))
        X.extend(strokes)
        y.extend([stroke] * len(strokes))
        groups.extend([person] * len(strokes))
    return np.array(X), np.array(y), np.array(groups)


if __name__ == "__main__":
    X, y, groups = build_dataset() # X = model input (strokes), y = labels (stroke types), groups = players
    print("X:", X.shape) # (number of strokes, 100 time steps, 6 sensor values)

    # Number of strokes per player and stroke type
    for person in np.unique(groups):
        counts = {}
        for stroke in np.unique(y):
            is_this_person = groups == person
            is_this_stroke = y == stroke
            counts[str(stroke)] = int(np.sum(is_this_person & is_this_stroke))
        print(person, counts)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    np.savez("data/processed/strokes.npz", X=X, y=y, groups=groups)
    print("Opgeslagen in data/processed/strokes.npz")