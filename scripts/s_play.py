"""What does MusicGen-large make of the chicken music people have made, and of single chickens?

Each extract of recordings.json (a list of recordings with their sources and licences, kept beside their files) is given to the model as audio tokens with
no text. Where does it lie along the direction of recorded chickens (s_meet's: AudioSet's chickens less its other animals), among the clips the model made
from captions? And how does the model go on, for GOES seconds from the first HEARD, at SEEDS seeds?

Kept in ~/out/s_play/<run>/: played.parquet, a row per extract, with its place as a share of the captions' clips it is above and what the taggers make of
it; went.parquet, a row per extract and seed, with what the taggers make of what was added; went/<extract>-<seed>.ogg.

python -m scripts.s_play <directory of recordings.json> <run of s_hear>/animals
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile
import torch

from chicken import recordings, run
from chicken.listen import CHICKEN, Listener
from chicken.model import FPS, RATE, MusicGen

HEARD, GOES, SEEDS = 5, 10, 4
BLOCKS = range(16, 33)  # where the direction tells the second source's chickens best


def axis(S, heard, layer):
    """The direction of recorded chickens at a block, and the mean and spread over AudioSet's recordings that it is measured in."""
    first = np.flatnonzero(heard.source == "audioset")
    x, thing = S[first, layer].astype(np.float32), heard.thing.iloc[first].to_numpy()
    m, s = x.mean(0), x.std(0).clip(1e-6)
    means = {a: ((x[thing == a] - m) / s).mean(0) for a in np.unique(thing)}
    v = means["chicken"] - np.mean([v for a, v in means.items() if a != "chicken"], 0)
    return v / np.linalg.norm(v), m, s


def main():
    d, src, hear = run.out(), os.path.expanduser(sys.argv[1]), run.at(f"s_hear/{sys.argv[2]}")
    items = json.load(open(f"{src}/recordings.json"))
    heard, S = pd.read_parquet(f"{hear}/heard.parquet"), np.load(f"{hear}/stream.npy", mmap_mode="r")
    model, listener = MusicGen(), Listener()
    index = [listener.labels.index(c) for c in CHICKEN]
    none = model.text([""]).none()
    axes = {b: axis(S, heard, b) for b in BLOCKS}
    captions = np.flatnonzero(heard.group == "caption")
    spread = {b: ((S[captions, b].astype(np.float32) - m) / s) @ v for b, (v, m, s) in axes.items()}
    os.makedirs(f"{d}/went", exist_ok=True)
    played, went = [], []
    for r in items:
        name = os.path.splitext(os.path.basename(r["extract"]))[0].removesuffix("_extract")
        audio, rate = soundfile.read(f"{src}/{os.path.basename(r['extract'])}", dtype="float32")
        if rate != RATE or audio.ndim > 1:
            raise ValueError(f"{name} is not mono at {RATE}")
        audio = audio * (0.1 / recordings.level(audio))
        codes = model.encode(torch.as_tensor(audio / max(1.0, np.abs(audio).max()))[None])[..., : 10 * FPS]
        stream = model.read(codes, none).stream[0].float().numpy()
        place = np.mean([(spread[b] < ((stream[b] - m) / s) @ v).mean() for b, (v, m, s) in axes.items()])
        tags = lambda x: {t: float(p[0, index].max()) for t, p in zip(("ast", "panns"), listener.tag(np.pad(x, (0, max(0, 5 * RATE - len(x))))[None]))}
        played.append(dict(name=name, place=place, seconds=len(audio) / RATE, **tags(audio)))
        start = codes[..., : HEARD * FPS]
        out = model.generate(none.repeat(SEEDS), 0, start.shape[-1] + GOES * FPS, start.expand(SEEDS, -1, -1))
        for seed, a in enumerate(model.decode(out).cpu().numpy()):
            soundfile.write(f"{d}/went/{name}-{seed}.ogg", a, RATE)
            went.append(dict(name=name, seed=seed, heard=start.shape[-1] / FPS, **tags(a[start.shape[-1] * RATE // FPS :])))
        print(played[-1], flush=True)
    pd.DataFrame(played).to_parquet(f"{d}/played.parquet")
    pd.DataFrame(went).to_parquet(f"{d}/went.parquet")


if __name__ == "__main__":
    main()
