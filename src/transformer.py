"""Fine-tune a Hugging Face transformer with our own PyTorch training loop
(no Trainer class): AdamW, linear warmup, gradient clipping, early stopping."""

import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import LABELS
from src.utils import macro_f1, set_seed

MAX_LEN = 128


def load_model(model_name):
    """Load tokenizer and a 3-class model whose outputs follow OUR label order
    (negative, neutral, positive)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    original = {v.lower(): k for k, v in model.config.id2label.items()}
    if set(original) == set(LABELS):
        # FinBERT already has a sentiment head, but in the order positive, negative, neutral.
        # Reorder its rows so output 0 = negative, 1 = neutral, 2 = positive.
        order = [original[name] for name in LABELS]
        head = model.classifier
        head.weight.data = head.weight.data[order].clone()
        head.bias.data = head.bias.data[order].clone()
    model.config.id2label = dict(enumerate(LABELS))
    model.config.label2id = {name: i for i, name in enumerate(LABELS)}
    return tokenizer, model


def predict_probs(model, tokenizer, texts, device, batch_size=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i : i + batch_size], padding=True, truncation=True,
                              max_length=MAX_LEN, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**batch).logits, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def fine_tune(model_name, train, val, seed, device, lr=2e-5, batch_size=16,
              max_epochs=5, patience=2, warmup_share=0.1, weight_decay=0.01):
    """Train one model with one seed. Returns the best model (by validation
    macro-F1) and a small log."""
    set_seed(seed)
    tokenizer, model = load_model(model_name)
    model.to(device)

    texts, labels = train.sentence.tolist(), torch.tensor(train.label_id.values)
    steps_per_epoch = int(np.ceil(len(texts) / batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(warmup_share * steps_per_epoch * max_epochs), steps_per_epoch * max_epochs
    )

    best_f1, best_state, bad_epochs, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(texts))
        for i in range(0, len(texts), batch_size):
            idx = order[i : i + batch_size]
            batch = tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                              max_length=MAX_LEN, return_tensors="pt").to(device)
            loss = model(**batch, labels=labels[idx].to(device)).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        val_f1 = macro_f1(val.label_id, predict_probs(model, tokenizer, val.sentence.tolist(), device).argmax(1))
        history.append(round(float(val_f1), 4))
        print(f"{model_name} seed {seed} epoch {epoch + 1}: val macro-F1 {val_f1:.4f} ({time.time() - start:.0f}s)")
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    log = {"val_macro_f1": float(best_f1), "val_f1_per_epoch": history,
           "train_seconds": round(time.time() - start, 1)}
    return model, tokenizer, log
