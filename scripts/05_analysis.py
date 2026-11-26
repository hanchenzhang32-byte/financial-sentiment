"""Step 5: analysis. Everything here is computed from results/predictions/*.csv.

Outputs (all in results/):
  results_table.csv / .md      mean and std of macro-F1 and accuracy per model
  by_agreement.csv             macro-F1 on 100%-agreement vs below-100% sentences
  model_comparison.png         one chart comparing all models
  confusion_matrix_<model>.png / .csv
  error_examples.csv / .md     real errors of the best model, grouped by type
  calibration.json, reliability_<model>.png
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data import LABELS, RESULTS_DIR
from src.utils import PRED_DIR, macro_f1

# Display name -> file prefix. Models with several seeds are averaged.
MODELS = {
    "TF-IDF + LogReg": "tfidf_logreg",
    "BiLSTM": "lstm_seed",
    "DistilBERT": "distilbert_seed",
    "FinBERT": "finbert_seed",
    "FinBERT (no fine-tuning)": "finbert_no_finetune",
    "Claude Opus 5.5 (zero-shot)": "claude_zero_shot",
}
COLORS = {"all": "#4C72B0", "100": "#55A868", "below100": "#C44E52"}


def runs_for(prefix):
    files = sorted(PRED_DIR.glob(f"{prefix}*.csv"))
    # 'claude_zero_shot' must not pick up the small trial file 'claude_zero_shot_first20'
    files = [f for f in files if "_first" not in f.stem and "_raw" not in f.stem]
    return [pd.read_csv(f) for f in files]


def metrics_for(df):
    full = df["agreement"] == 100
    return {
        "macro_f1": macro_f1(df.label_id, df.pred_id),
        "accuracy": float((df.label_id == df.pred_id).mean()),
        "f1_agree100": macro_f1(df.label_id[full], df.pred_id[full]),
        "f1_below100": macro_f1(df.label_id[~full], df.pred_id[~full]),
    }


# ---------- results table ----------
rows = []
for name, prefix in MODELS.items():
    runs = runs_for(prefix)
    if not runs:
        print("no results for", name)
        continue
    m = pd.DataFrame([metrics_for(r) for r in runs])
    row = {"model": name, "n_seeds": len(runs)}
    for col in m.columns:
        row[f"{col}_mean"] = m[col].mean()
        row[f"{col}_std"] = m[col].std(ddof=1) if len(runs) > 1 else 0.0
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(RESULTS_DIR / "results_table.csv", index=False)


def fmt(mean, std, n):
    return f"{mean:.3f} ± {std:.3f}" if n > 1 else f"{mean:.3f}"


md = ["| Model | Seeds | Macro-F1 | Accuracy | Macro-F1 (100% agree) | Macro-F1 (<100% agree) |",
      "|---|---|---|---|---|---|"]
for _, r in table.iterrows():
    md.append(f"| {r.model} | {r.n_seeds} | {fmt(r.macro_f1_mean, r.macro_f1_std, r.n_seeds)} | "
              f"{fmt(r.accuracy_mean, r.accuracy_std, r.n_seeds)} | "
              f"{fmt(r.f1_agree100_mean, r.f1_agree100_std, r.n_seeds)} | "
              f"{fmt(r.f1_below100_mean, r.f1_below100_std, r.n_seeds)} |")
(RESULTS_DIR / "results_table.md").write_text("\n".join(md) + "\n")
table[["model", "f1_agree100_mean", "f1_agree100_std", "f1_below100_mean", "f1_below100_std"]].to_csv(
    RESULTS_DIR / "by_agreement.csv", index=False)
print("\n".join(md))

# ---------- comparison chart ----------
fig, ax = plt.subplots(figsize=(11, 5.5))
x = np.arange(len(table))
w = 0.27
multi_seed = table["n_seeds"] > 1
for k, (col, label, color) in enumerate([
    ("macro_f1", "All test sentences", COLORS["all"]),
    ("f1_agree100", "100% annotator agreement", COLORS["100"]),
    ("f1_below100", "Below 100% agreement", COLORS["below100"]),
]):
    # error bars only where there are several seeds
    yerr = np.where(multi_seed, table[f"{col}_std"], np.nan)
    bars = ax.bar(x + (k - 1) * w, table[f"{col}_mean"], w, yerr=yerr, capsize=3, label=label, color=color)
    ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
names = [f"{m}\n(seen this data before)" if m.startswith("FinBERT") else m for m in table["model"]]
names = [f"{n}\n[3 seeds]" if s > 1 else n for n, s in zip(names, table["n_seeds"])]
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("Macro-F1 on test set (721 sentences)")
ax.set_ylim(0, 1.12)
ax.set_title("Financial PhraseBank: macro-F1 by model and label agreement (error bars = std over 3 seeds)")
ax.legend(loc="upper center", ncol=3, fontsize=9, frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
plt.close(fig)

# ---------- best fine-tuned model: chosen by mean VALIDATION macro-F1 ----------
val_scores = {}
for name, prefix in [("DistilBERT", "distilbert_seed"), ("FinBERT", "finbert_seed")]:
    files = sorted(PRED_DIR.glob(f"{prefix}*.json"))
    if files:
        val_scores[name] = np.mean([json.loads(f.read_text())["val_macro_f1"] for f in files])
best_name = max(val_scores, key=val_scores.get)
best_prefix = MODELS[best_name]
# use the seed with the best validation score (the same one the API serves)
seed_files = sorted(PRED_DIR.glob(f"{best_prefix}*.json"))
best_run = max(seed_files, key=lambda f: json.loads(f.read_text())["val_macro_f1"]).stem
best = pd.read_csv(PRED_DIR / f"{best_run}.csv")
print("best model (by validation):", best_name, best_run)
(RESULTS_DIR / "best_model.json").write_text(json.dumps(
    {"model": best_name, "run": best_run, "model_dir": f"models/{best_prefix.replace('_seed', '')}",
     "mean_val_macro_f1": val_scores}, indent=2))

# ---------- confusion matrices ----------
for name, df in [(best_name, best), ("TF-IDF + LogReg", runs_for("tfidf_logreg")[0])] + (
        [("Claude Opus 5.5 (zero-shot)", runs_for("claude_zero_shot")[0])] if runs_for("claude_zero_shot") else []):
    cm = confusion_matrix(df.label_id, df.pred_id, labels=[0, 1, 2])
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS], columns=[f"pred_{l}" for l in LABELS]).to_csv(
        RESULTS_DIR / f"confusion_matrix_{slug}.csv")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_matrix_{slug}.png", dpi=150)
    plt.close(fig)

# ---------- error examples, grouped by simple rules ----------
NEGATION = re.compile(r"\b(not|no|never|without|neither|nor)\b|n't", re.I)
CONTRAST = re.compile(r"\b(but|while|whereas|although|however|despite)\b", re.I)
UP = re.compile(r"\b(rose|rise|increased?|grew|grow|up|higher|gain(ed)?|added|improved|widened)\b", re.I)
DOWN = re.compile(r"\b(fell|fall|decreased?|declined?|down|lower|dropped|lost|loss|cut|narrowed|weaker)\b", re.I)
EVENT = re.compile(r"\b(contract|order|agreement|deal|invest\w*|acqui\w*|launch\w*|employ\w*|hire\w*|deliver\w*|"
                   r"construct\w*|sign\w*|stake|joint venture|expan\w*)\b", re.I)


def error_type(sentence):
    """Simple keyword rules. A sentence gets the first type that matches."""
    has_number = bool(re.search(r"\d", sentence))
    if CONTRAST.search(sentence) or (UP.search(sentence) and DOWN.search(sentence)):
        return "mixed news (good and bad in one sentence)"
    if NEGATION.search(sentence):
        return "negation"
    if has_number and (UP.search(sentence) or DOWN.search(sentence)):
        return "numbers / change in a figure"
    if EVENT.search(sentence):
        return "business event (order, deal, investment): positive or just neutral?"
    return "other"


errors = best[best.label_id != best.pred_id].copy()
errors["true"] = errors.label_id.map(dict(enumerate(LABELS)))
errors["predicted"] = errors.pred_id.map(dict(enumerate(LABELS)))
errors["confidence"] = errors[[f"prob_{l}" for l in LABELS]].max(axis=1).round(3)
errors["type"] = errors.sentence.map(error_type)
type_counts = errors["type"].value_counts()
type_counts.to_csv(RESULTS_DIR / "error_type_counts.csv")

# pick up to 5 per type, most confident errors first (deterministic)
examples = (errors.sort_values("confidence", ascending=False)
            .groupby("type", sort=False).head(5)
            .sort_values(["type", "confidence"], ascending=[True, False]))
examples = examples[["type", "sentence", "true", "predicted", "confidence", "agreement"]]
examples.to_csv(RESULTS_DIR / "error_examples.csv", index=False)
lines = [f"# Error examples: {best_name} ({best_run})", "",
         f"{len(errors)} errors out of {len(best)} test sentences.", "",
         "Error counts by type (simple keyword rules, a sentence gets the first matching type):", ""]
lines += [f"- {t}: {c}" for t, c in type_counts.items()]
# label quality: how often is the model wrong on high vs low agreement sentences?
err_by_agree = best.assign(wrong=best.label_id != best.pred_id).groupby("agreement")["wrong"].agg(["sum", "count"])
err_by_agree["error_rate"] = (err_by_agree["sum"] / err_by_agree["count"]).round(4)
err_by_agree.rename(columns={"sum": "errors", "count": "sentences"}).to_csv(RESULTS_DIR / "error_rate_by_agreement.csv")
lines += ["", "Error rate by annotator agreement:", ""]
lines += [f"- {lvl}% agreement: {int(r['sum'])} errors / {int(r['count'])} sentences ({r.error_rate:.1%})"
          for lvl, r in err_by_agree.iterrows()]
for t, group in examples.groupby("type", sort=False):
    lines += ["", f"## {t}", "", "| Sentence | True | Predicted | Confidence | Agreement |", "|---|---|---|---|---|"]
    lines += [f"| {r.sentence.replace('|', '/')} | {r.true} | {r.predicted} | {r.confidence} | {r.agreement}% |"
              for r in group.itertuples()]
(RESULTS_DIR / "error_examples.md").write_text("\n".join(lines) + "\n")

# ---------- calibration of the best model ----------


def calibration(df, n_bins=10):
    probs = df[[f"prob_{l}" for l in LABELS]].to_numpy()
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == df.label_id.to_numpy())
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc, avg_conf = correct[mask].mean(), conf[mask].mean()
        ece += mask.mean() * abs(acc - avg_conf)  # weighted by share of sentences in the bin
        bins.append({"bin_low": lo, "bin_high": hi, "count": int(mask.sum()),
                     "accuracy": float(acc), "mean_confidence": float(avg_conf)})
    return float(ece), bins


ece, bins = calibration(best)
tfidf_ece, _ = calibration(runs_for("tfidf_logreg")[0])
(RESULTS_DIR / "calibration.json").write_text(json.dumps(
    {"model": best_run, "ece_10_bins": ece, "tfidf_logreg_ece_10_bins": tfidf_ece, "bins": bins}, indent=2))

b = pd.DataFrame(bins)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
ax.bar(b.bin_low + 0.05, b.accuracy, width=0.09, alpha=0.7, color=COLORS["all"], label="Accuracy in bin")
ax.plot(b.mean_confidence, b.accuracy, "o-", color="black", label="(mean confidence, accuracy)")
for r in b.itertuples():
    ax.text(r.bin_low + 0.05, r.accuracy + 0.02, str(r.count), ha="center", fontsize=7)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Model confidence (max probability)")
ax.set_ylabel("Accuracy")
ax.set_title(f"Reliability: {best_run}\nECE = {ece:.3f} (numbers = sentences per bin)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "reliability_best_model.png", dpi=150)
plt.close(fig)
print("ECE", ece, "TF-IDF ECE", tfidf_ece)
