"""Step 2: baselines. TF-IDF + logistic regression, and a BiLSTM (3 seeds)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.data import load_splits
from src.lstm import LSTMClassifier, Vocab
from src.utils import macro_f1, save_predictions, set_seed

SEEDS = [1, 2, 3]
train, val, test = load_splits()

# ---------- TF-IDF + logistic regression ----------
# Pick C on the validation set, then score the test set once.
best_c, best_f1 = None, -1
for c in [0.1, 0.3, 1, 3, 10, 30]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=c, max_iter=2000, class_weight="balanced"),
    )
    model.fit(train.sentence, train.label_id)
    f1 = macro_f1(val.label_id, model.predict(val.sentence))
    print(f"TF-IDF C={c}: val macro-F1 {f1:.4f}")
    if f1 > best_f1:
        best_c, best_f1 = c, f1
model.set_params(logisticregression__C=best_c).fit(train.sentence, train.label_id)
save_predictions("tfidf_logreg", test, model.predict_proba(test.sentence),
                 {"best_C": best_c, "val_macro_f1": best_f1})


# ---------- BiLSTM ----------
def predict_probs(model, vocab, texts, device, batch_size=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids, lengths = vocab.batch(texts[i : i + batch_size])
            out.append(torch.softmax(model(ids.to(device), lengths), dim=1).cpu())
    return torch.cat(out).numpy()


def train_lstm(seed, max_epochs=30, patience=5, batch_size=32):
    set_seed(seed)
    device = torch.device("cpu")  # a small LSTM is faster and more reproducible on CPU than on MPS
    vocab = Vocab(train.sentence.tolist())
    model = LSTMClassifier(len(vocab.itos)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # class weights help the small 'negative' class
    counts = np.bincount(train.label_id, minlength=3)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(train) / (3 * counts), dtype=torch.float32).to(device))

    texts, labels = train.sentence.tolist(), torch.tensor(train.label_id.values)
    best_f1, best_state, bad_epochs = -1, None, 0
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(texts))
        for i in range(0, len(texts), batch_size):
            idx = order[i : i + batch_size]
            ids, lengths = vocab.batch([texts[j] for j in idx])
            loss = loss_fn(model(ids.to(device), lengths), labels[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        f1 = macro_f1(val.label_id, predict_probs(model, vocab, val.sentence.tolist(), device).argmax(1))
        print(f"LSTM seed {seed} epoch {epoch + 1}: val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, bad_epochs = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    probs = predict_probs(model, vocab, test.sentence.tolist(), device)
    save_predictions(f"lstm_seed{seed}", test, probs, {"val_macro_f1": best_f1, "epochs_run": epoch + 1})


for seed in SEEDS:
    train_lstm(seed)
