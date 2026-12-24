"""Is -core a working part of a word to MusicGen-large, so that chickencore is chicken and core?

"<word> music", "<word>core music", "<word>-core music" and, as another suffix genres are named with, "<word>wave music", SEEDS clips each at the same
noise. The words of KNOWN make genres older than the model with -core; those of RECENT make ones of about 2020 on, or names of online styles, which its captions can
hardly have had; those of OURS make none that we found, but for farmcore, a track of Joost and horsegiirL's, and Clown Core, a band.

Kept in ~/out/s_core/<run>/<model>/: clips.parquet, a row per clip (group: known, recent or ours; style: the suffix); codes.npy in the same order, or
audio.npy from Stable Audio 3.

python -m scripts.s_core <musicgen or stableaudio>
"""

import os
import sys

import numpy as np
import pandas as pd

from chicken import run
from chicken.model import FPS, MusicGen
from chicken.second import StableAudio

KNOWN = ("hard", "metal", "grind", "break", "night", "speed", "death", "math", "slow", "sad")
RECENT = ("digi", "daria", "sigil", "glitch", "dream", "weird", "cottage", "goblin", "kid", "crab", "maid")
OURS = ("chicken", "duck", "turkey", "goose", "cow", "pig", "rooster", "hen", "dog", "cat", "farm", "clown", "kitchen", "table", "engine")
SUFFIXES, SEEDS, SECONDS, ROWS = ("", "core", "-core", "wave"), 32, 10, 128


def main():
    d = f"{run.out()}/{sys.argv[1]}"
    os.makedirs(d, exist_ok=True)
    jobs = [(f"{w}{s} music", g, w, s) for g, ws in dict(known=KNOWN, recent=RECENT, ours=OURS).items() for w in ws for s in SUFFIXES]
    if sys.argv[1] == "musicgen":
        model, size = MusicGen(), ROWS // SEEDS
        play = lambda prompts: model.generate(model.text(prompts).repeat(SEEDS), 0, SECONDS * FPS, draws=SEEDS).cpu().numpy().astype(np.int16)
    elif sys.argv[1] == "stableaudio":
        model, size = StableAudio(), 1
        play = lambda prompts: model.play(prompts * SEEDS, 0, SECONDS).numpy().astype(np.float16)
    else:
        raise ValueError(f"no model {sys.argv[1]}")
    rows, made = [], []
    for i in range(0, len(jobs), size):
        made.append(play([j[0] for j in jobs[i : i + size]]))
        rows += [dict(prompt=p, group=g, word=w, style=s, seed=k) for p, g, w, s in jobs[i : i + size] for k in range(SEEDS)]
        print(jobs[i][0], flush=True)
    np.save(f"{d}/{'codes' if sys.argv[1] == 'musicgen' else 'audio'}.npy", np.concatenate(made))
    pd.DataFrame(rows).rename_axis("clip").reset_index().to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
