"""Load Financial PhraseBank, build one table with an agreement column,
remove duplicates and make one stratified train/val/test split."""

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# File name in the zip -> agreement level (percent of annotators that agreed)
AGREEMENT_FILES = {
    50: "Sentences_50Agree.txt",
    66: "Sentences_66Agree.txt",
    75: "Sentences_75Agree.txt",
    100: "Sentences_AllAgree.txt",
}

NEAR_DUP_THRESHOLD = 0.95  # cosine similarity of character n-gram TF-IDF
SPLIT_SEED = 42


def download_raw():
    """Download the zip from Hugging Face (the repo uses a loading script,
    so we parse the raw text files ourselves)."""
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
        local_dir=DATA_DIR / "raw",
    )
    return Path(zip_path)


def read_agreement_file(zip_path, file_name):
    """Each line looks like: 'sentence text@label'."""
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        member = [n for n in zf.namelist() if n.endswith(file_name)][0]
        text = zf.read(member).decode("latin-1")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sentence, label = line.rsplit("@", 1)
        rows.append({"sentence": sentence.strip(), "label": label.strip()})
    return pd.DataFrame(rows)


def build_table(zip_path):
    """One row per sentence in the 50% file. 'agreement' is the highest
    agreement file the sentence also appears in."""
    table = read_agreement_file(zip_path, AGREEMENT_FILES[50])
    table["agreement"] = 50
    for level in [66, 75, 100]:
        other = read_agreement_file(zip_path, AGREEMENT_FILES[level])
        in_level = table["sentence"].isin(set(other["sentence"]))
        table.loc[in_level, "agreement"] = level
    return table


def normalise(sentence):
    """Lowercase, keep only letters and digits, collapse spaces."""
    sentence = re.sub(r"[^a-z0-9]+", " ", sentence.lower())
    return sentence.strip()


def different_numbers(a, b):
    """True if each sentence has numbers the other does not have.
    Example: 'order is USD 2.2 mn' vs 'order is USD 2.3 mn'. These are the same
    template with different facts, so we do not treat them as duplicates."""
    nums_a = set(re.findall(r"\d+(?:[.,]\d+)?", a.replace(" .", ".")))
    nums_b = set(re.findall(r"\d+(?:[.,]\d+)?", b.replace(" .", ".")))
    return bool(nums_a - nums_b) and bool(nums_b - nums_a)


def find_duplicate_groups(sentences):
    """Group sentences that are exact, normalised or near duplicates.
    Returns a group id per sentence and a table of the near-duplicate pairs."""
    n = len(sentences)
    parent = list(range(n))  # simple union-find

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    # 1) same text after normalising (this covers exact duplicates too)
    first_seen = {}
    for i, s in enumerate(sentences):
        key = normalise(s)
        if key in first_seen:
            union(i, first_seen[key])
        else:
            first_seen[key] = i

    # 2) near duplicates: character n-gram TF-IDF cosine similarity
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
        [normalise(s) for s in sentences]
    )
    similarity = (vectors @ vectors.T).tocoo()
    pairs = []
    for i, j, sim in zip(similarity.row, similarity.col, similarity.data):
        if i < j and sim >= NEAR_DUP_THRESHOLD and not different_numbers(sentences[i], sentences[j]):
            pairs.append((i, j, sim))
            union(i, j)

    groups = np.array([find(i) for i in range(n)])
    pair_table = pd.DataFrame(
        [
            {"sentence_a": sentences[i], "sentence_b": sentences[j], "similarity": round(float(s), 4)}
            for i, j, s in pairs
        ]
    )
    return groups, pair_table


def remove_duplicates(table):
    """Keep one row per duplicate group. If a group has conflicting labels
    we drop the whole group, because we cannot know the right label."""
    table = table.reset_index(drop=True)
    exact_dup_count = int(table.duplicated("sentence").sum())
    groups, near_pairs = find_duplicate_groups(table["sentence"].tolist())
    table["group"] = groups

    kept, conflicts = [], []
    for _, group in table.groupby("group", sort=False):
        if group["label"].nunique() > 1:
            conflicts.append(group)
            continue
        row = group.iloc[0].copy()
        row["agreement"] = group["agreement"].max()
        kept.append(row)

    clean = pd.DataFrame(kept).drop(columns="group").reset_index(drop=True)
    conflict_table = (
        pd.concat(conflicts).drop(columns="group") if conflicts else pd.DataFrame()
    )
    report = {
        "rows_before": len(table),
        "exact_duplicate_rows": exact_dup_count,
        "rows_in_duplicate_groups": int((table.groupby("group")["sentence"].transform("size") > 1).sum()),
        "near_duplicate_pairs_found": len(near_pairs),
        "groups_with_conflicting_labels": len(conflicts),
        "rows_dropped_for_conflict": int(sum(len(g) for g in conflicts)),
        "rows_after": len(clean),
    }
    return clean, report, near_pairs, conflict_table


def make_split(table, seed=SPLIT_SEED):
    """One 70/15/15 split, stratified by label and agreement level together."""
    strata = table["label"] + "_" + table["agreement"].astype(str)
    train, rest = train_test_split(table, test_size=0.30, stratify=strata, random_state=seed)
    rest_strata = rest["label"] + "_" + rest["agreement"].astype(str)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest_strata, random_state=seed)
    table = table.copy()
    table["split"] = "train"
    table.loc[val.index, "split"] = "val"
    table.loc[test.index, "split"] = "test"
    table["label_id"] = table["label"].map(LABEL2ID)
    return table


def load_splits():
    """Read the prepared table and return train, val, test DataFrames."""
    table = pd.read_csv(DATA_DIR / "phrasebank_clean.csv")
    return (
        table[table.split == "train"].reset_index(drop=True),
        table[table.split == "val"].reset_index(drop=True),
        table[table.split == "test"].reset_index(drop=True),
    )
