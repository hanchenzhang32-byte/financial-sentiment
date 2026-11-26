"""A simple word-level BiLSTM classifier built from scratch in PyTorch."""

import re
from collections import Counter

import torch
from torch import nn

PAD, UNK = 0, 1


def tokenize(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?|[%€$+-]", text.lower())


class Vocab:
    def __init__(self, texts, min_count=2):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_count)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, max_len=64):
        ids = [self.stoi.get(tok, UNK) for tok in tokenize(text)][:max_len]
        return ids or [UNK]

    def batch(self, texts):
        """Turn a list of texts into a padded tensor and their true lengths."""
        encoded = [self.encode(t) for t in texts]
        lengths = torch.tensor([len(e) for e in encoded])
        padded = torch.zeros(len(encoded), int(lengths.max()), dtype=torch.long)
        for i, e in enumerate(encoded):
            padded[i, : len(e)] = torch.tensor(e)
        return padded, lengths


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden=128, n_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, lengths):
        x = self.dropout(self.embedding(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        # h has shape (2, batch, hidden): last state of the forward and backward pass
        h = torch.cat([h[0], h[1]], dim=1)
        return self.out(self.dropout(h))
