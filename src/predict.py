"""Load a saved fine-tuned model and predict the sentiment of sentences."""

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import LABELS, RESULTS_DIR, ROOT

MAX_LEN = 128


def default_model_dir():
    """MODEL_DIR env var if set, otherwise the best model chosen in the analysis step."""
    if os.environ.get("MODEL_DIR"):
        return Path(os.environ["MODEL_DIR"])
    best = json.loads((RESULTS_DIR / "best_model.json").read_text())
    return ROOT / best["model_dir"]


class SentimentPredictor:
    def __init__(self, model_dir=None):
        model_dir = Path(model_dir or default_model_dir())
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()  # CPU is fine for single sentences

    @torch.no_grad()
    def predict(self, sentence):
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError("sentence must be a non-empty string")
        batch = self.tokenizer(sentence, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        probs = torch.softmax(self.model(**batch).logits, dim=-1)[0].tolist()
        best = max(range(len(LABELS)), key=lambda i: probs[i])
        return {
            "label": LABELS[best],
            "probabilities": {name: round(p, 4) for name, p in zip(LABELS, probs)},
        }
