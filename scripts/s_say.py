"""Can a model that is asked for a person saying a word say it?

Each name of s_match in each of ASKS, at SEEDS seeds, SECONDS seconds long, and what a transcriber hears in the clip. Stable Audio 3 is asked with the start its makers advise as well as
without. Then what is said, if anything, in its clips for the shops and for plain music, as s_second played them.

Kept in ~/out/s_say/<run>/: said.parquet, a row per clip; <model>.npy, the audio in its order.

python -m scripts.s_say <musicgen-medium, audiogen, stableaudio> ...
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.voices import Transcriber
from scripts.s_hear import SETS
from scripts.s_match import load

ASKS = ('a person saying "{}"', "a man says {}")
START = {"stableaudio": ("", "TrackType: SFX, ", "TrackType: Music, VocalType: Vocal, ")}
MUSIC = ("chicken shop music", "kebab shop music", "coffee shop music", "fish and chip shop music", "music")
SEEDS, SECONDS, LENGTH, ROWS = 16, 3, 10, 64


def main():
    d, rows = run.out(), []
    words = sorted({w for s in SETS.values() for w in s.audioset.values()})
    for name in sys.argv[1:]:
        model, asked = load(name), []
        for start in START.get(name, ("",)):
            asked += [dict(prompt=start + a.format(w), word=w, start=start, ask=a, seconds=SECONDS) for a in ASKS for w in words]
        audio = []
        for i in range(0, len(asked), ROWS // SEEDS):
            some = [a for a in asked[i : i + ROWS // SEEDS] for _ in range(SEEDS)]
            audio += list(model.play([a["prompt"] for a in some], i, SECONDS).numpy())
            rows += [dict(model=name, seed=j % SEEDS, **a) for j, a in enumerate(some)]
        if name == "stableaudio":
            for p in MUSIC:
                audio += list(model.play([p] * 32, 0, LENGTH).numpy())
                rows += [dict(model=name, seed=s, prompt=p, word="", start="", ask="", seconds=LENGTH) for s in range(32)]
        del model
        torch.cuda.empty_cache()
        hears = Transcriber()
        for r, t in zip(rows[-len(audio) :], hears(audio)):
            r["said"] = t
        del hears
        torch.cuda.empty_cache()
        out = np.zeros((len(audio), LENGTH * 32000), np.float16)
        for x, a in zip(out, audio):
            x[: min(len(a), len(x))] = a[: len(x)]
        np.save(f"{d}/{name}.npy", out)
        said = pd.DataFrame(rows)
        said.to_parquet(f"{d}/said.parquet")
        mine = said[(said.model == name) & (said.word != "")]
        mine = mine.assign(right=[w in t.lower() for w, t in zip(mine.word, mine.said)])
        print(mine.groupby(["model", "start", "ask"]).right.agg(["sum", "count"]).to_string(), flush=True)
        print(mine[mine.right].word.value_counts().to_dict(), flush=True)
        for p in MUSIC:
            print(p, said[(said.model == name) & (said.prompt == p)].said.tolist()[:32], flush=True)


if __name__ == "__main__":
    main()
