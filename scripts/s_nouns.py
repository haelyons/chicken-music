"""What does the music of a noun sound like, whatever the noun, and whose music is most like chicken's?

"<word> music" for NOUNS nouns drawn from those of a run of s_sweep, and for every word of chicken/words.py, SEEDS clips each; and, for
chicken and the animals beside it (DEEP), every template of chicken/vocabulary.py at DEEP_SEEDS seeds, so that what goes with a
word can be told from what goes with one wording of it. Every prompt draws the same noise.

Kept in ~/out/s_nouns/<run>/: clips.parquet, a row per clip; codes.npy in the same order.

python -m scripts.s_nouns <run of s_sweep>
"""

import sys
import time

import numpy as np
import pandas as pd

from chicken import run
from chicken.model import FPS, MusicGen
from chicken.vocabulary import TEMPLATES
from chicken.words import GROUPS

NOUNS, SEEDS, DEEP_SEEDS, SECONDS, ROWS = 1500, 8, 32, 5, 128
DEEP = ("chicken", "duck", "turkey", "goose", "cow", "pig", "sheep", "horse", "dog", "cat", "bird", "rooster", "hen", "kitchen", "table", "engine")


def main():
    d, words, model = run.out(), pd.read_parquet(f"{run.of('s_sweep', sys.argv[1])}/words.parquet"), MusicGen()
    nouns = words.word[words.stratum == "noun"].sample(NOUNS, random_state=0)
    wide = dict.fromkeys([*nouns, *(w for ws in GROUPS.values() for w in ws), *DEEP])
    jobs = [(TEMPLATES[0].format(w), w, 0, SEEDS) for w in wide] + [(t.format(w), w, i, DEEP_SEEDS) for w in DEEP for i, t in enumerate(TEMPLATES)]
    rows, codes, began = [], [], time.time()
    for seeds in (SEEDS, DEEP_SEEDS):
        some = [j for j in jobs if j[3] == seeds]
        for i in range(0, len(some), ROWS // seeds):
            batch = some[i : i + ROWS // seeds]
            got = model.generate(model.text([j[0] for j in batch]).repeat(seeds), 0, SECONDS * FPS, draws=seeds)
            codes.append(got.cpu().numpy().astype(np.int16))
            rows += [dict(prompt=p, group="wide" if seeds == SEEDS else "deep", word=w, template=t, seed=s) for p, w, t, _ in batch for s in range(seeds)]
            print(f"{seeds} seeds, {i} of {len(some)}, {time.time() - began:.0f} s", flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(codes))
    pd.DataFrame(rows).rename_axis("clip").reset_index().to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
