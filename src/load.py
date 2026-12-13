from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

def read_sensor_data(zip_file) -> tuple[np.ndarray, np.ndarray]:
    """
    Read the sensor data from a phyphox zip.

    zip_file can be a path or an open file (for example an upload).
    Returns: times (n,) and sensor data (n, 6).
    The 6 columns are: acc x, acc y, acc z, rot x, rot y, rot z.
    """
    with zipfile.ZipFile(zip_file) as z:
        acc = pd.read_csv(z.open("Linear Accelerometer.csv"))
        gyr = pd.read_csv(z.open("Gyroscope.csv"))

    if len(acc) != len(gyr):
        raise ValueError("Accelerometer and gyroscope have a different number of samples")

    times = acc["Time (s)"].to_numpy()
    # Drop the time column (column 0) and put the x/y/z columns of both sensors side by side
    data = np.concatenate([acc.iloc[:, 1:].to_numpy(), gyr.iloc[:, 1:].to_numpy()], axis=1)
    return times, data


def load_recording(zip_path: str | Path) -> tuple[np.ndarray, np.ndarray, str, str]:
    """
    Read a recording from data/raw, with player and stroke type taken from the file name.

    Returns: times (n,), sensor data (n, 6), player, stroke type.
    """
    zip_path = Path(zip_path)
    person, stroke = zip_path.stem.rsplit("_", 1) # "person_a_forehand" -> "person_a", "forehand"
    times, data = read_sensor_data(zip_path)
    return times, data, person, stroke


if __name__ == "__main__":
   # Quick check: read all recordings and print a summary
    for path in sorted(Path("data/raw").glob("*.zip")):
        times, data, person, stroke = load_recording(path)
        print(f"{person:10s} {stroke:9s} {len(times):5d} metingen, {times[-1] - times[0]:.1f} s")