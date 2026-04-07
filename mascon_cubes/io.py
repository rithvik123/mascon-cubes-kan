from pathlib import Path
import numpy as np


def save_csv(path: Path, header: str, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        data,
        delimiter=",",
        header=header,
        comments="",
    )
    print(f"Saved: {path}")


def load_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)