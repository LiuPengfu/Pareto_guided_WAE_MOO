"""Common data paths, workbook input and reproducibility settings."""

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "training_data.xlsx"
MODEL_DIR = BASE_DIR / "outputs" / "models"
ELEMENT_COLUMNS = ["Ti", "Ni", "Cu", "Hf", "Co", "Zr", "Pd", "V"]
PROCESS_COLUMNS = ["CR", "Atemp", "Atime"]
INPUT_COLUMNS = ELEMENT_COLUMNS + PROCESS_COLUMNS
TARGET_COLUMNS = ["hysteresis", "enthalpy"]


def load_training_data(path=DATA_PATH):
    data = pd.read_excel(path, sheet_name="training_data")
    required = INPUT_COLUMNS + TARGET_COLUMNS
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing training columns: {missing}")
    if len(data) < 2 or not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("Training data must contain at least two finite numeric rows.")
    if (data["enthalpy"] <= 0).any():
        raise ValueError("Enthalpy must contain positive magnitudes. Convert negative labels before training.")
    return data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_output_dir(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path
