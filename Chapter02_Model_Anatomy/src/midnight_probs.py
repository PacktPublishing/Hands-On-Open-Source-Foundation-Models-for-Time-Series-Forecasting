"""Recompute Chronos-T5-Small's probabilities for the first forecast hour (midnight on 24 October 2017).

The decoder's first step gives a probability for every token in the vocabulary. Figure 2.1 shows the 25 bins
around the forecast, and this script saves the 50 bins from token ID 2150 to 2199, which hold more than 99% of
the probability. It uses the same checkpoint, context and settings as src/chronos_lab.py.

Run from the chapter folder in the Chronos environment:
    python src/midnight_probs.py --out runs/midnight_probs.csv
The shipped copy is results/chronos/midnight_probs.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from chronos_lab import ROOT, load_snapshot, load_window

FIRST_ID, LAST_ID = 2150, 2199


def midnight_probabilities(checkpoint_dir=None):
    import torch

    pipeline = load_snapshot(checkpoint_dir)
    past, _ = load_window()
    x = torch.tensor(past.OT.to_numpy(), dtype=torch.float32)[None, :]
    ids, mask, _ = pipeline.tokenizer.context_input_transform(x)
    t5 = pipeline.model.model
    start = torch.full((1, 1), t5.config.decoder_start_token_id, dtype=torch.long)
    with torch.inference_mode():
        logits = t5(input_ids=ids, attention_mask=mask, decoder_input_ids=start).logits[0, -1]
    probs = torch.softmax(logits.float(), dim=-1).numpy()   # temperature 1, as in the sampled forecast
    tokens = np.arange(FIRST_ID, LAST_ID + 1)
    return tokens, probs[tokens].astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, help="Pinned local Hugging Face snapshot")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/midnight_probs.csv")
    args = parser.parse_args()
    tokens, probs = midnight_probabilities(args.checkpoint_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["token_id", "probability"])
        writer.writerows((int(t), repr(float(p))) for t, p in zip(tokens, probs))
    print(f"Wrote {args.out}: {len(tokens)} bins holding {probs.sum():.1%} of the probability; "
          f"most likely token {int(tokens[probs.argmax()])}")


if __name__ == "__main__":
    main()
