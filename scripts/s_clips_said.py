"""Which clips stand for what a model does when it is asked for a person saying a word? The first SEEDS of a run of s_say for WORDS, in its first wording and with no start; none is chosen by ear.

Kept in ~/out/s_clips_said/<run>/: <model>/<word>-<seed>.mp3, evened to the same loudness; clips.parquet, a row per file, with what the transcriber heard.

python -m scripts.s_clips_said <run of s_say>
"""

import os
import sys

import numpy as np
import pandas as pd
import soundfile

from chicken import recordings, run
from chicken.model import RATE
from scripts.s_say import ASKS

SEEDS, WORDS = 3, ("chicken", "duck", "cow", "cat", "sheep", "dog", "piano", "guitar")


def main():
    d, src = run.out(), run.of("s_say", sys.argv[1])
    clips, audio = pd.read_parquet(f"{src}/clips.parquet"), np.load(f"{src}/audio.npy", mmap_mode="r")
    clips = clips[clips.word.isin(WORDS) & (clips.seed < SEEDS) & (clips.start == "") & (clips.ask == ASKS[0])]
    files = []
    for i, c in zip(clips.index, clips.itertuples()):
        a = audio[i].astype(np.float32)
        a = a * (0.1 / recordings.level(a))
        files.append(f"{c.model}/{c.word}-{c.seed}.mp3")
        os.makedirs(f"{d}/{c.model}", exist_ok=True)
        soundfile.write(f"{d}/{files[-1]}", a / max(1.0, np.abs(a).max()), RATE, format="MP3")
    clips.assign(file=files).to_parquet(f"{d}/clips.parquet")
    print(clips.groupby("model").size().to_string())


if __name__ == "__main__":
    main()
