"""Step 4: zero-shot classification of the TEST set with the Claude API.

The key is read from the ANTHROPIC_API_KEY environment variable (or a .env file,
which is git-ignored). It is never written in the code.

Usage:
  python scripts/04_llm_zero_shot.py --estimate   # print a cost estimate, no API calls
  python scripts/04_llm_zero_shot.py              # run on the test set
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dotenv import load_dotenv

from src.data import LABELS, ROOT, load_splits
from src.utils import PRED_DIR, save_predictions

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.00, 20.00  # USD per million tokens (Claude Opus 5.5)

SYSTEM = (
    "You classify the sentiment of one sentence from financial news, from the point of view "
    "of an investor in the company mentioned. Answer with exactly one word: negative, neutral or positive. "
    "positive = good news for the company or its investors (e.g. profit up, new order). "
    "negative = bad news (e.g. sales down, losses, layoffs). "
    "neutral = factual or no clear effect."
)


def classify(client, sentence):
    start = time.time()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": sentence}],
        output_config={"effort": "low"},
        # if a safety filter declines the request, the API retries on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    seconds = time.time() - start
    text = "".join(b.text for b in response.content if b.type == "text").strip().lower()
    label = next((name for name in LABELS if name in text), None)
    return {
        "label": label,
        "raw": text,
        "stop_reason": response.stop_reason,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "seconds": seconds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="only the first N test sentences")
    args = parser.parse_args()

    _, _, test = load_splits()
    if args.limit:
        test = test.head(args.limit)

    if args.estimate:
        # rough guide: about 1.3 tokens per word, plus the system prompt
        words = test.sentence.str.split().str.len()
        input_tokens = int(((words + len(SYSTEM.split())) * 1.3 + 15).sum())
        for out_per in (10, 100, 300):
            cost = input_tokens * PRICE_IN / 1e6 + len(test) * out_per * PRICE_OUT / 1e6
            print(f"{len(test)} sentences, ~{input_tokens} input tokens, {out_per} output tokens each: ${cost:.2f}")
        return

    load_dotenv(ROOT / ".env")
    import anthropic

    # reads ANTHROPIC_API_KEY from the environment; the timeout stops a dropped connection
    # (for example after the laptop sleeps) from hanging forever, and failed requests are retried
    client = anthropic.Anthropic(timeout=60, max_retries=5)
    wall_start = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: classify(client, s), test.sentence))
    wall_seconds = time.time() - wall_start

    # One-hot "probabilities": the LLM gives a label, not a probability.
    # An unparseable answer counts as 'neutral' (the majority class) and is reported.
    probs = np.zeros((len(test), 3))
    unparsed = 0
    for i, r in enumerate(results):
        if r["label"] is None:
            unparsed += 1
            probs[i, LABELS.index("neutral")] = 1
        else:
            probs[i, LABELS.index(r["label"])] = 1

    in_tok = sum(r["input_tokens"] for r in results)
    out_tok = sum(r["output_tokens"] for r in results)
    cost = in_tok * PRICE_IN / 1e6 + out_tok * PRICE_OUT / 1e6
    extra = {
        "model": MODEL,
        "n_sentences": len(test),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_cost_usd": round(cost, 4),
        "cost_per_1000_sentences_usd": round(cost / len(test) * 1000, 4),
        "mean_seconds_per_request": round(float(np.mean([r["seconds"] for r in results])), 3),
        "wall_seconds_per_sentence_8_parallel": round(wall_seconds / len(test), 3),
        "unparsed_answers": unparsed,
        "refusals": sum(r["stop_reason"] == "refusal" for r in results),
    }
    name = "claude_zero_shot" if not args.limit else f"claude_zero_shot_first{args.limit}"
    save_predictions(name, test, probs, extra)
    PRED_DIR.joinpath(f"{name}_raw.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
