"""Do the findings hold in a newer model of another kind, one that has heard chickens?

Stable Audio 3 Medium base (chicken/second.py) plays every prompt of chicken/words.py at SEEDS seeds; reads the words of a run of s_sweep in every template on
CLIPS clips it played for "music"; and hears the recordings of each set of s_hear, their loudest SECONDS seconds, and its own clips, with no text.

Kept in ~/out/s_second/<run>/, each as the script it stands for keeps it: made/ (s_generate; audio.npy in place of tokens), words/ (s_sweep, without the start
token), animals/ and instruments/ (s_hear).

python -m scripts.s_second <run of s_sweep>
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

from chicken import recordings, run
from chicken.second import StableAudio
from chicken.model import RATE
from chicken.vocabulary import TEMPLATES
from chicken.words import cells
from scripts.s_hear import SETS

SEEDS, CLIPS, SECONDS, LENGTH, BATCH = 32, 2, 5, 10, 64


def store(d, total, shape):
    os.makedirs(d, exist_ok=True)
    return {k: np.lib.format.open_memmap(f"{d}/{k}.npy", "w+", np.float16, (total, *shape, w)) for k, w in dict(stream=1536, mlp=6144).items()}


def main():
    d, model = run.out(), StableAudio()
    L = len(model.blocks)
    rows, audio = [], []
    for c in cells():
        audio.append(model.play([c.prompt] * SEEDS, 0, LENGTH).numpy())
        rows += [dict(prompt=c.prompt, group=c.group, word=c.word, style=c.style, seed=s) for s in range(SEEDS)]
        print(c.prompt, flush=True)
    audio, made = np.concatenate(audio), pd.DataFrame(rows).rename_axis("clip").reset_index()
    os.makedirs(f"{d}/made", exist_ok=True)
    np.save(f"{d}/made/audio.npy", audio.astype(np.float16))
    made.to_parquet(f"{d}/made/clips.parquet")

    words = pd.read_parquet(f"{run.of('s_sweep', sys.argv[1])}/words.parquet")
    save = store(f"{d}/words", len(words), (len(TEMPLATES), L))
    words.to_parquet(f"{d}/words/words.parquet")
    same = model.encode(audio[made.index[made.prompt == "music"][:CLIPS], : SECONDS * RATE])
    for t, template in enumerate(TEMPLATES):
        for i in range(0, len(words), BATCH):
            prompts = [template.format(w) for w in words.word[i : i + BATCH]]
            given = model.given([p for p in prompts for _ in range(CLIPS)], SECONDS)
            r = model.read(same.repeat(len(prompts), 1, 1), given)
            for k, x in save.items():
                x[i : i + BATCH, t] = getattr(r, k).float().unflatten(0, (len(prompts), CLIPS)).mean(1).half().numpy()
        print(template, flush=True)

    none = model.given([""] * BATCH, SECONDS)
    for name, things in SETS.items():
        found, names = things.found()
        calls = [recordings.alone(recordings.loudest(r.audio, SECONDS), SECONDS) for r in found] + [a[: SECONDS * RATE].astype(np.float32) for a in audio]
        table = pd.DataFrame([dict(source=r.source, id=r.id, origin=r.origin, label=r.label, thing=names[r.label]) for r in found])
        save = store(f"{d}/{name}", len(calls), (L,))
        for i in range(0, len(calls), BATCH):
            z = model.encode(np.stack(calls[i : i + BATCH]))
            r = model.read(z, none if len(z) == BATCH else model.given([""] * len(z), SECONDS), text=False)
            for k, x in save.items():
                x[i : i + BATCH] = getattr(r, k).numpy()
        pd.concat([table, made.assign(source="s_second")], ignore_index=True).to_parquet(f"{d}/{name}/heard.parquet")
        print(name, len(found), flush=True)


if __name__ == "__main__":
    main()
