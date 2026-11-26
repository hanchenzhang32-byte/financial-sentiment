"""Step 3: fine-tune DistilBERT and FinBERT with 3 seeds each.
Also scores FinBERT with no fine-tuning, as a check (FinBERT was originally
trained on Financial PhraseBank, so it may have seen our test sentences)."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ROOT, load_splits
from src.transformer import fine_tune, load_model, predict_probs
from src.utils import PRED_DIR, get_device, save_predictions

MODELS = {"distilbert": "distilbert-base-uncased", "finbert": "ProsusAI/finbert"}
SEEDS = [1, 2, 3]
MODEL_DIR = ROOT / "models"

train, val, test = load_splits()
device = get_device()
print("device:", device)

# FinBERT as downloaded, no fine-tuning
tokenizer, model = load_model(MODELS["finbert"])
probs = predict_probs(model.to(device), tokenizer, test.sentence.tolist(), device)
save_predictions("finbert_no_finetune", test, probs)

for short_name, hf_name in MODELS.items():
    chosen = MODEL_DIR / short_name / "chosen_run.json"
    best_val = json.loads(chosen.read_text())["val_macro_f1"] if chosen.exists() else -1.0
    for seed in SEEDS:
        run = f"{short_name}_seed{seed}"
        if (PRED_DIR / f"{run}.json").exists():  # lets us resume if interrupted
            print("skip", run)
            continue
        model, tokenizer, log = fine_tune(hf_name, train, val, seed, device)
        probs = predict_probs(model, tokenizer, test.sentence.tolist(), device)
        save_predictions(run, test, probs, log)
        # keep the seed with the best VALIDATION score for the API (never pick on test)
        if log["val_macro_f1"] > best_val:
            best_val = log["val_macro_f1"]
            out = MODEL_DIR / short_name
            shutil.rmtree(out, ignore_errors=True)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            (out / "chosen_run.json").write_text(json.dumps({"run": run, **log}, indent=2))
