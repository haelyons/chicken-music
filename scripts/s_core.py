"""Is -core a working part of a word to MusicGen-large, so that chickencore is chicken and core?

"<word> music", "<word>core music", "<word>-core music" and, as another suffix genres are named with, "<word>wave music", SEEDS clips each at the same
noise. The words of KNOWN make genres older than the model with -core; those of RECENT make ones of about 2020 on, or names of online styles, which its captions can
hardly have had; those of OURS make none that we found, but for farmcore, a track of Joost and horsegiirL's, and Clown Core, a band.

Kept in ~/out/s_core/<run>/: clips.parquet, a row per clip (group: known, recent or ours; style: the suffix); codes.npy in the same order.

python -m scripts.s_core
"""

import numpy as np
import pandas as pd

from chicken import run
from chicken.model import FPS, MusicGen

KNOWN = ("hard", "metal", "grind", "break", "night", "speed", "death", "math", "slow", "sad")
RECENT = ("digi", "daria", "sigil", "glitch", "dream", "weird", "cottage", "goblin", "kid", "crab", "maid")
OURS = ("chicken", "duck", "turkey", "goose", "cow", "pig", "rooster", "hen", "dog", "cat", "farm", "clown", "kitchen", "table", "engine")
SUFFIXES, SEEDS, SECONDS, ROWS = ("", "core", "-core", "wave"), 32, 10, 128


def main():
    d, model = run.out(), MusicGen()
    jobs = [(f"{w}{s} music", g, w, s) for g, ws in dict(known=KNOWN, recent=RECENT, ours=OURS).items() for w in ws for s in SUFFIXES]
    rows, codes = [], []
    for i in range(0, len(jobs), ROWS // SEEDS):
        batch = jobs[i : i + ROWS // SEEDS]
        codes.append(model.generate(model.text([j[0] for j in batch]).repeat(SEEDS), 0, SECONDS * FPS, draws=SEEDS).cpu().numpy().astype(np.int16))
        rows += [dict(prompt=p, group=g, word=w, style=s, seed=k) for p, g, w, s in batch for k in range(SEEDS)]
        print(batch[0][0], flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(codes))
    pd.DataFrame(rows).rename_axis("clip").reset_index().to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
