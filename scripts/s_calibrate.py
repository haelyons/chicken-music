"""How loud must a chicken be, under music and after MusicGen's codec, for the taggers to hear it, and what else do they take for one?

Each recording of a chicken, a crow, a cow, a dog, a pig or a sheep (ESC-50; chickens of FSD50K too) is heard as it was recorded, after
the codec, and in the middle of a clip s_generate made from a caption that names no animal, at each of LEVELS decibels over
the music and after the codec.

Kept in ~/out/s_calibrate/<run>/heard.parquet: a row per recording and condition, with each tagger's highest probability over
listen.CHICKEN and its probability of each.

python -m scripts.s_calibrate <run of s_generate>
"""

import sys

import numpy as np
import pandas as pd
import soundfile
import torch

from chicken import recordings, run
from chicken.listen import CHICKEN, Listener
from chicken.model import MusicGen

LEVELS = (10, 0, -10, -20)
SECONDS = 5  # of each recording, its loudest


def main():
    src, d = run.of("s_generate", sys.argv[1]), run.out()
    clips = pd.read_parquet(f"{src}/clips.parquet")
    music = [soundfile.read(f"{src}/audio/{c:05d}.ogg", dtype="float32")[0] for c in clips["clip"][clips.group == "caption"]]
    found = recordings.esc50(("hen", "rooster", "crow", "cow", "dog", "pig", "sheep")) + recordings.fsd50k("Chicken_and_rooster")
    print(pd.Series([(r.source, r.label) for r in found]).value_counts().to_string(), flush=True)
    model, listener = MusicGen(), Listener()
    index = [listener.labels.index(c) for c in CHICKEN]

    def codec(audio):
        return np.concatenate([model.decode(model.encode(torch.as_tensor(audio[i : i + 32]))).cpu().numpy() for i in range(0, len(audio), 32)])

    calls = [recordings.loudest(r.audio, SECONDS) for r in found]
    alone = np.stack([recordings.alone(c) for c in calls])
    heard = {"recorded": alone, "codec": codec(alone)}
    for db in LEVELS:
        heard[f"{db:+d} dB"] = codec(np.stack([recordings.mix(c, music[i % len(music)], db) for i, c in enumerate(calls)]))
    rows = []
    for condition, audio in heard.items():
        ast, panns = (p[:, index] for p in listener.tag(audio))
        for r, a, p in zip(found, ast, panns, strict=True):
            rows.append(dict(source=r.source, id=r.id, origin=r.origin, label=r.label, condition=condition, ast=a.max(), panns=p.max())
                        | {f"ast {c}": x for c, x in zip(CHICKEN, a)} | {f"panns {c}": x for c, x in zip(CHICKEN, p)})
        print(condition, flush=True)
    pd.DataFrame(rows).to_parquet(f"{d}/heard.parquet")


if __name__ == "__main__":
    main()
