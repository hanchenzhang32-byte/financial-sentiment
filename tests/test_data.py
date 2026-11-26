import pandas as pd
import pytest

from src.data import DATA_DIR, different_numbers, find_duplicate_groups, load_splits, normalise, remove_duplicates

CLEAN = DATA_DIR / "phrasebank_clean.csv"
needs_data = pytest.mark.skipif(not CLEAN.exists(), reason="run scripts/01_prepare_data.py first")


@needs_data
def test_no_sentence_in_two_splits():
    train, val, test = load_splits()
    sets = [set(df.sentence.map(normalise)) for df in (train, val, test)]
    assert not sets[0] & sets[1]
    assert not sets[0] & sets[2]
    assert not sets[1] & sets[2]


@needs_data
def test_split_sizes_are_about_70_15_15():
    train, val, test = load_splits()
    total = len(train) + len(val) + len(test)
    assert abs(len(train) / total - 0.70) < 0.01
    assert abs(len(val) / total - 0.15) < 0.01
    assert abs(len(test) / total - 0.15) < 0.01


@needs_data
def test_agreement_and_labels_are_valid():
    table = pd.read_csv(CLEAN)
    assert set(table.agreement) <= {50, 66, 75, 100}
    assert set(table.label) == {"negative", "neutral", "positive"}
    assert table.sentence.is_unique


def test_remove_duplicates_on_toy_data():
    toy = pd.DataFrame({
        "sentence": [
            "Sales rose 5 % .", "Sales rose 5 % .",               # exact duplicate, same label
            "No financial details were disclosed .",
            "no financial details were disclosed",               # same after normalising
            "The order is worth EUR 2.2 mn .", "The order is worth EUR 2.3 mn .",  # different numbers: keep both
            "Profit fell .", "Profit fell !",                    # duplicate with conflicting labels: drop both
        ],
        "label": ["positive", "positive", "neutral", "neutral", "neutral", "neutral", "negative", "positive"],
        "agreement": [50, 100, 66, 75, 100, 100, 50, 50],
    })
    clean, report, _, _ = remove_duplicates(toy)
    assert len(clean) == 4
    assert report["groups_with_conflicting_labels"] == 1
    # the kept copy gets the highest agreement in its group
    assert clean.loc[clean.sentence == "Sales rose 5 % .", "agreement"].item() == 100


@needs_data
def test_no_near_duplicates_left_in_clean_table():
    table = pd.read_csv(CLEAN)
    groups, pairs = find_duplicate_groups(table.sentence.tolist())
    assert len(pairs) == 0
    assert len(set(groups)) == len(table)


def test_different_numbers():
    assert different_numbers("order is USD 2.2 mn", "order is USD 2.3 mn")
    assert not different_numbers("In August 2007 , orders", "In August , orders")
    assert not different_numbers("no numbers here", "no numbers there")
