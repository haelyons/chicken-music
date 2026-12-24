"""At which blocks does a word enter the music?

One prompt is played with the blocks of a window reading another of as many tokens, and with every block but the window's reading it: "duck music" with
"chicken music", and, as a pair the model should know, "piano music" with "guitar music". Every clip draws the same noise at the same seed, so the same
clip can be followed from one prompt to the other.

Kept in ~/out/s_enter/<run>/: clips.parquet, a row per clip (group: the pair; word: only or but; layer: the window's first block, -1 where no block or every
block reads the second prompt); codes.npy in the same order.

python -m scripts.s_enter
"""

import numpy as np
import pandas as pd

from chicken import run
from chicken.model import FPS, MusicGen

PAIRS = (("duck music", "chicken music"), ("piano music", "guitar music"))
WIDTH, SEEDS, SECONDS = 6, 64, 10


def main():
    d, model = run.out(), MusicGen()
    blocks, rows, codes = range(len(model.layers)), [], []
    for a, b in PAIRS:
        base, other = (model.text([p]).repeat(SEEDS) for p in (a, b))
        if base.states.shape != other.states.shape:
            raise ValueError(f"{a} and {b} differ in tokens")
        jobs = [("only", -1, []), ("but", -1, blocks)]
        for w in range(0, len(blocks), WIDTH):
            window = blocks[w : w + WIDTH]
            jobs += [("only", w, window), ("but", w, [i for i in blocks if i not in window])]
        for word, w, layers in jobs:
            with model.reading(layers, other):
                codes.append(model.generate(base, 0, SECONDS * FPS).cpu().numpy().astype(np.int16))
            rows += [dict(prompt=a, group=b, word=word, layer=w, seed=s) for s in range(SEEDS)]
            print(a, b, word, w, flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(codes))
    pd.DataFrame(rows).rename_axis("clip").reset_index().to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
