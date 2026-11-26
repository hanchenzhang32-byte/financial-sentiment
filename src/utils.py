"""Small helpers shared by all scripts: seeds, device, metrics, saving predictions."""

import json
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data import LABELS, RESULTS_DIR

PRED_DIR = RESULTS_DIR / "predictions"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)


def scores(y_true, y_pred):
    return {"macro_f1": float(macro_f1(y_true, y_pred)), "accuracy": float(accuracy_score(y_true, y_pred))}


def save_predictions(name, test_df, probs, extra=None):
    """Save one CSV per model run: sentence, true label, agreement, predicted label, probabilities.
    Every result in the analysis is computed from these files."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    probs = np.asarray(probs, dtype=float)
    out = test_df[["sentence", "label_id", "agreement"]].copy()
    out["pred_id"] = probs.argmax(axis=1)
    for i, name_i in enumerate(LABELS):
        out[f"prob_{name_i}"] = probs[:, i]
    out.to_csv(PRED_DIR / f"{name}.csv", index=False)
    result = scores(out["label_id"], out["pred_id"])
    if extra:
        result.update(extra)
    (PRED_DIR / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(name, result)
    return result


def load_predictions(name):
    return pd.read_csv(PRED_DIR / f"{name}.csv")
