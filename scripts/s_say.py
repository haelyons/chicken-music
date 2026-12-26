"""Can a model that is asked for a person saying a word say it, and what does it make in its place?

Each name of s_match in each of ASKS, at SEEDS seeds, SECONDS seconds long, and what a transcriber hears in the clip. Stable Audio 3 is asked with each of the starts its makers use as well
as without. s_listen then says what else is in the clips.

Kept in ~/out/s_say/<run>/: clips.parquet, a row per clip, with what is said in it; audio.npy in its order.

python -m scripts.s_say <musicgen-medium, audiogen, stableaudio> ...
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.model import RATE
from chicken.voices import Transcriber
from scripts.s_hear import SETS
from scripts.s_match import load

ASKS = ('a person saying "{}"', "a man says {}")
START = {"stableaudio": ("", "TrackType: SFX, ", "TrackType: Music, VocalType: Vocal, ")}
SEEDS, SECONDS, WORDS = 16, 3, 4  # words at a time


def main():
    d, kinds = run.out(), {w: k for k, s in SETS.items() for w in sorted(set(s.audioset.values()))}
    rows, audio = [], []
    for name in sys.argv[1:]:
        model = load(name)
        asked = [dict(model=name, prompt=start + a.format(w), word=w, group=k, start=start, ask=a) for start in START.get(name, ("",)) for a in ASKS for w, k in kinds.items()]
        for i in range(0, len(asked), WORDS):
            some = [dict(a, seed=s) for a in asked[i : i + WORDS] for s in range(SEEDS)]
            audio.append(model.play([a["prompt"] for a in some], i, SECONDS).numpy()[:, : SECONDS * RATE])
            rows += some
        print(name, len(asked), flush=True)
        del model
        torch.cuda.empty_cache()
    audio = np.concatenate(audio)
    clips = pd.DataFrame(rows).rename_axis("clip").reset_index().assign(said=Transcriber()(list(audio)))
    np.save(f"{d}/audio.npy", audio.astype(np.float16))
    clips.to_parquet(f"{d}/clips.parquet")
    right = [w in t.lower() for w, t in zip(clips.word, clips.said)]
    print(clips.assign(right=right).groupby(["model", "start", "ask"]).right.agg(["sum", "count"]).to_string(), clips.said[right].tolist(), flush=True)


if __name__ == "__main__":
    main()
