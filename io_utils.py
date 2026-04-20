import json
import pickle
import numpy as np
import csv
from pathlib import Path
from typing import Any


def save_state_json(data: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_state_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def save_pickle(data: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def export_to_csv(history: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([f"dim_{i}" for i in range(history.shape[1])])
        writer.writerows(history)
