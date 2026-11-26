"""Step 1: download data, build one table, check duplicates, split, save reports."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import (
    AGREEMENT_FILES, DATA_DIR, RESULTS_DIR, build_table, download_raw,
    make_split, read_agreement_file, remove_duplicates,
)

out = RESULTS_DIR / "data_checks"
out.mkdir(parents=True, exist_ok=True)

zip_path = download_raw()

# Check 1: are the four versions really nested?
files = {lvl: read_agreement_file(zip_path, name) for lvl, name in AGREEMENT_FILES.items()}
sets = {lvl: set(df["sentence"]) for lvl, df in files.items()}
nesting = {
    "rows_per_file": {str(lvl): len(df) for lvl, df in files.items()},
    "unique_sentences_per_file": {str(lvl): len(s) for lvl, s in sets.items()},
    "66_subset_of_50": sets[66] <= sets[50],
    "75_subset_of_66": sets[75] <= sets[66],
    "100_subset_of_75": sets[100] <= sets[75],
}
# Same sentence must have the same label in every file it appears in
merged = files[50].drop_duplicates("sentence").merge(
    files[100].drop_duplicates("sentence"), on="sentence", suffixes=("_50", "_100")
)
nesting["label_mismatch_50_vs_100"] = int((merged.label_50 != merged.label_100).sum())

# Check 2: build one table and remove duplicates
table = build_table(zip_path)
clean, dup_report, near_pairs, conflicts = remove_duplicates(table)
near_pairs.to_csv(out / "near_duplicate_pairs.csv", index=False)
conflicts.to_csv(out / "duplicate_label_conflicts.csv", index=False)

# Check 3: one stratified split on the clean table
clean = make_split(clean)
clean.to_csv(DATA_DIR / "phrasebank_clean.csv", index=False)

# Check 4: no sentence appears in two splits (exact or normalised)
from src.data import normalise
norm = clean["sentence"].map(normalise)
leak = int(norm.groupby(norm).apply(lambda s: clean.loc[s.index, "split"].nunique() > 1).sum())

# Check 5: class balance overall, by agreement level and by split
balance_overall = clean["label"].value_counts().rename("count").to_frame()
balance_overall["share"] = (balance_overall["count"] / len(clean)).round(4)
balance_overall.to_csv(out / "class_balance_overall.csv")

by_agreement = pd.crosstab(clean["agreement"], clean["label"], margins=True)
by_agreement.to_csv(out / "class_balance_by_agreement.csv")
by_split = pd.crosstab([clean["split"], clean["agreement"] == 100], clean["label"], margins=True)
by_split.index = by_split.index.set_names(["split", "agreement_is_100"])
by_split.to_csv(out / "class_balance_by_split.csv")

summary = {
    "nesting": nesting,
    "duplicates": dup_report,
    "split_sizes": clean["split"].value_counts().to_dict(),
    "sentences_in_more_than_one_split": leak,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))
print(balance_overall)
print(by_agreement)
print(by_split)
