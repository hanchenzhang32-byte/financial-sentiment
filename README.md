# Financial News Sentiment with Transformers

[![CI](https://github.com/hanchenzhang32-byte/financial-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/hanchenzhang32-byte/financial-sentiment/actions/workflows/ci.yml)

**Question:** On short sentences from financial news, does a fine-tuned transformer beat simpler models and a large language model used with no training? And how much does label quality (how far human annotators agreed) change the results?

**Short answer** (all numbers come from files in [`results/`](results/)):

- Fine-tuned DistilBERT (macro-F1 **0.837 ± 0.006** over 3 seeds) clearly beats TF-IDF + logistic regression (**0.748**) and a BiLSTM trained from scratch (**0.669 ± 0.009**).
- Claude Opus 5.5 with no training at all (zero-shot) scores **0.847**, slightly above fine-tuned DistilBERT, at about **$1.45 per 1,000 sentences**.
- FinBERT gets the highest scores (**0.875 ± 0.004** fine-tuned, **0.877** without any fine-tuning), but it was originally trained on this same dataset, so its score is not a fair comparison (see [Limitations](#limitations)).
- **Label quality matters a lot.** Every model scores far higher on sentences that all annotators agreed on (DistilBERT: 0.952) than on the rest (0.739). The best model gets **3.0%** of 100%-agreement sentences wrong but **34.8%** of 50%-agreement sentences.

![Model comparison](results/model_comparison.png)

## Data and licence

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014): 4,846 English sentences from financial news about Finnish companies. Each sentence was labelled negative, neutral or positive by 5 to 8 annotators with finance knowledge. The dataset comes in four versions by how many annotators agreed: at least 50%, 66%, 75%, or all of them (100%).

> Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782–796.

Licence: **CC BY-NC-SA 3.0** (attribution, non-commercial, share-alike). The data is **not** included in this repository. `scripts/01_prepare_data.py` downloads it from Hugging Face. The Hugging Face repo uses an old loading script, so the code downloads the raw zip file and parses the text files directly.

## Data checks

These checks matter most, because a mistake here makes every later number wrong. The outputs are in [`results/data_checks/`](results/data_checks/).

1. **The four versions are nested.** Every sentence in the 66% file is also in the 50% file, and so on (checked: all `true`). The same sentence never has a different label in the 50% and 100% files (0 mismatches). So I build **one table** from the 50% file and add an `agreement` column: the highest level each sentence appears in.
2. **Duplicates.** The 50% file has 8 exact duplicate rows. I also look for near duplicates by normalising the text (lowercase, letters and digits only) and comparing character n-gram TF-IDF vectors (cosine similarity ≥ 0.95). One extra rule: two similar sentences with *different numbers* (for example "order is USD 2.2 mn" vs "USD 2.3 mn") are **not** duplicates. They are the same template with different facts, and the label can rightly differ. In total, 73 rows fall into duplicate groups. I keep one row per group, with the group's highest agreement. **8 groups had conflicting labels** (the same sentence, sometimes word for word, labelled both neutral and positive), so I dropped all 16 of those rows. Final table: **4,801 sentences**. See [`duplicate_label_conflicts.csv`](results/data_checks/duplicate_label_conflicts.csv) and [`near_duplicate_pairs.csv`](results/data_checks/near_duplicate_pairs.csv).
3. **One split.** A single seeded (seed 42) train / validation / test split of 70 / 15 / 15 (**3,360 / 720 / 721** sentences), stratified by label *and* agreement level together. I never split each version separately: because the versions are nested, that would put the same sentence in both training and test data. A test checks that **0** sentences appear in more than one split.
4. **Class balance.** The classes are imbalanced, so macro-F1 is the main metric:

| | negative | neutral | positive | total |
|---|---|---|---|---|
| All | 604 (12.6%) | 2,843 (59.2%) | 1,354 (28.2%) | 4,801 |
| 50% agreement | 90 | 336 | 190 | 616 |
| 66% agreement | 94 | 382 | 278 | 754 |
| 75% agreement | 117 | 749 | 317 | 1,183 |
| 100% agreement | 303 | 1,376 | 569 | 2,248 |

## Models

| Model | What it is | Training |
|---|---|---|
| TF-IDF + logistic regression | Word and word-pair counts, weighted by TF-IDF, with a linear classifier | `C` chosen on validation; class-balanced weights |
| BiLSTM | Word embeddings + bidirectional LSTM, built from scratch in PyTorch | Adam, class-weighted loss, early stopping (patience 5), 3 seeds |
| DistilBERT | `distilbert-base-uncased`, a general English transformer | Own PyTorch loop: AdamW (lr 2e-5, weight decay 0.01), linear warmup (10% of steps) then decay, gradient clipping at 1.0, batch 16, up to 5 epochs, early stopping on validation macro-F1 (patience 2), 3 seeds |
| FinBERT | `ProsusAI/finbert`, BERT further trained on financial text | Same loop as DistilBERT. Its existing output layer is reordered to our label order instead of being thrown away |
| FinBERT (no fine-tuning) | FinBERT exactly as downloaded | None. Used as a leakage check |
| Claude Opus 5.5 | Zero-shot LLM through the Anthropic API | None. A short instruction plus the sentence; test set only |

Transformers were trained on Apple MPS (M4). In the final run, DistilBERT runs took 4.6 to 6.1 minutes and FinBERT seeds 1 and 2 took 6.0 and 7.8 minutes. The time saved for FinBERT seed 3 includes hours when the Mac was asleep, so it is not a real training time.

## Results

Test set, 721 sentences. Mean ± standard deviation over 3 seeds where there are seeds ([`results_table.csv`](results/results_table.csv)):

| Model | Seeds | Macro-F1 | Accuracy | Macro-F1 (100% agree) | Macro-F1 (<100% agree) |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 1 | 0.748 | 0.793 | 0.869 | 0.634 |
| BiLSTM | 3 | 0.669 ± 0.009 | 0.731 ± 0.011 | 0.803 ± 0.016 | 0.546 ± 0.006 |
| DistilBERT | 3 | 0.837 ± 0.006 | 0.852 ± 0.005 | 0.952 ± 0.000 | 0.739 ± 0.012 |
| FinBERT ⚠ | 3 | 0.875 ± 0.004 | 0.887 ± 0.001 | 0.960 ± 0.001 | 0.801 ± 0.008 |
| FinBERT, no fine-tuning ⚠ | 1 | 0.877 | 0.889 | 0.953 | 0.814 |
| Claude Opus 5.5 (zero-shot) | 1 | 0.847 | 0.849 | 0.944 | 0.763 |

⚠ FinBERT was trained on Financial PhraseBank before we downloaded it (see Limitations).

**Claude API** ([`claude_zero_shot.json`](results/predictions/claude_zero_shot.json)): 721 sentences, total cost **$1.04**, **$1.45 per 1,000 sentences**, **0.96 s** average per request (0.12 s per sentence with 8 requests in parallel). Every answer could be parsed, with 0 refusals. A 20-sentence trial run before the first full run cost another $0.02 ([`claude_zero_shot_first20.json`](results/predictions/claude_zero_shot_first20.json)).

**Confusion matrices.** The best model (FinBERT seed 1) mostly mixes up neutral and positive (27 neutral sentences called positive, 28 positive called neutral). Claude's most common mistake is calling neutral sentences positive (63 of 429). See [`confusion_matrix_finbert.png`](results/confusion_matrix_finbert.png) and [`confusion_matrix_claude_opus_5_5_zero_shot.png`](results/confusion_matrix_claude_opus_5_5_zero_shot.png).

**Errors** ([`error_examples.md`](results/error_examples.md)). The best model makes 81 errors on 721 test sentences. Grouped with simple keyword rules: 14 involve numbers or a change in a figure (for example "net loss widened to 3.2 mln euro" called positive), 12 are business events where it is unclear whether the news is positive or just neutral (orders, deals, investments), 6 mix good and bad news in one sentence, 1 involves negation, and 48 have none of these patterns. The file shows 16 real examples.

**Label quality** ([`error_rate_by_agreement.csv`](results/error_rate_by_agreement.csv)), error rate of the best model:

| Annotator agreement | Errors | Sentences | Error rate |
|---|---|---|---|
| 100% | 10 | 338 | 3.0% |
| 75% | 15 | 178 | 8.4% |
| 66% | 24 | 113 | 21.2% |
| 50% | 32 | 92 | 34.8% |

**Calibration** ([`calibration.json`](results/calibration.json)). Expected calibration error (10 bins) of the best model is **0.037** (TF-IDF: 0.035). The model is slightly overconfident when its confidence is between 0.6 and 0.9.

![Reliability chart](results/reliability_best_model.png)

## What I learned

- **Pre-training is the big win.** The jump from TF-IDF (0.748) to DistilBERT (0.837) is far larger than the differences between the transformers. With only 3,360 training sentences, an LSTM learned from scratch was worse than TF-IDF.
- **An LLM with no training is competitive.** Claude zero-shot (0.847) slightly beat fine-tuned DistilBERT with no training data at all, but it costs money for every prediction and is slower than a local model.
- **Check whether your pre-trained model has seen your test data.** FinBERT without any fine-tuning already scored 0.877, and fine-tuning it on our split did not improve it (0.875 ± 0.004). That is a sign the model had already learned this dataset.
- **Many "errors" are disagreements about the label.** The error rate climbs from 3.0% to 34.8% as annotator agreement falls, and 8 sentence groups in the raw data carry conflicting labels. A large part of what is left is label noise, not model failure.
- **Data checks change the results.** Because the four versions are nested, splitting each one on its own would leak test sentences into training. Building one table first prevents that.

## How to run

Needs Python 3.11 (tested on macOS with an Apple M4; Apple MPS is used if available, otherwise CPU).

```bash
git clone https://github.com/hanchenzhang32-byte/financial-sentiment.git
cd financial-sentiment
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Optional, for the Claude step (costs about $1). The key is read from the environment and never written in code:

```bash
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
```

Rerun everything (data, all models, analysis, tests; roughly 40 to 50 minutes on an M4, so keep the laptop plugged in and awake):

```bash
./run.sh
```

Or one step at a time: `scripts/01_prepare_data.py`, `02_baselines.py`, `03_train_transformers.py`, `04_llm_zero_shot.py` (use `--estimate` to see the cost first), `05_analysis.py`. Seeds are fixed. Small differences across machines and PyTorch versions are possible.

### API

```bash
.venv/bin/python app/app.py      # local, port 8000
# or with Docker (after training, so models/finbert exists)
docker build --build-arg MODEL_PATH=models/finbert -t financial-sentiment .
docker run -p 8000:8000 financial-sentiment
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"sentence": "Net sales fell by 30 % and the company cut 200 jobs ."}'
# {"label":"negative","probabilities":{"negative":0.9751,"neutral":0.0198,"positive":0.0051}}
```

The output above is from a real test of the Docker container ([`docker_api_test.txt`](results/docker_api_test.txt)). The API serves the FinBERT seed with the best **validation** score. The test set was never used to choose a model.

### Tests

```bash
.venv/bin/python -m pytest -q
```

15 tests: no sentence in two splits, split sizes, no duplicates left, the duplicate rules, the prediction function, and the API (bad input returns HTTP 400).

## Reproducibility check

I ran `run.sh` a second time from a clean state (no saved results or models) and compared every result file with the first run ([`reproducibility_check.csv`](results/reproducibility_check.csv); first Claude run: [`claude_zero_shot_run1.json`](results/predictions/claude_zero_shot_run1.json)):

- **Identical:** data checks and split, TF-IDF, all 3 BiLSTM seeds, all 3 FinBERT seeds, FinBERT without fine-tuning, and the error rates by agreement level.
- **Tiny differences:** DistilBERT seeds moved by at most 0.0013 macro-F1 (the Apple GPU is not fully deterministic), so the mean stayed 0.837.
- **Claude** went from 0.853 in the first run to 0.847 in this one, with the same prompt. An API model is not fully deterministic, so its result should be read as roughly 0.85. The README shows the second run.

## Project structure

```
scripts/   01_prepare_data.py … 05_analysis.py  (one script per step)
src/       data.py (loading, checks, split), lstm.py, transformer.py (training loop),
           predict.py, utils.py (seeds, metrics, saving predictions)
app/       app.py (Flask API), requirements.txt (for Docker)
tests/     test_data.py, test_api.py
results/   every number and chart in this README; predictions/ has the metrics of each model run
           (the per-sentence prediction CSVs are not committed because they contain the test sentences)
```

## Limitations

- **FinBERT has seen this data.** According to its model card, `ProsusAI/finbert` was fine-tuned on Financial PhraseBank, which very likely includes many of our test sentences. Its scores are therefore optimistic and not a fair comparison. DistilBERT is the fair "fine-tuned transformer" result. I still serve FinBERT in the API because it is the best model on validation data, but a real system should be evaluated on new data.
- **Small dataset.** 721 test sentences, and only 89 negative ones, so one or two predictions move the scores. The standard deviations cover seeds only, not different data splits.
- **Older news.** The sentences come from news about Finnish companies, and the years they mention are mostly in the late 2000s, so language and topics may differ from news today.
- **Labels are opinions.** Sentiment here means the annotators' view of the effect on the company's stock price. At 50% agreement, almost half the annotators disagreed with the label.
- **Claude results.** One prompt and two runs (0.853 and 0.847), no prompt tuning, and the model is updated over time, so the result may change. The LLM returns a label, not a probability, so it is not part of the calibration analysis.
- **Error types** come from simple keyword rules, not careful manual labelling.
