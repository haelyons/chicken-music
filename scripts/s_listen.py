"""What do listeners that are not people hear in the clips of a run of s_generate?

Kept in ~/out/s_listen/<run>/, in the order of that run's clips: ast.npy and panns.npy, each tagger's probability of each
class of labels.json; clap.npy, CLAP's vector of the clip; signal.parquet, measures of the signal. words.npy holds CLAP's vectors of
words.json: every prompt, and WORDS.

python -m scripts.s_listen <run of s_generate>
"""

import json
import sys

import numpy as np
import pandas as pd
import soundfile

from chicken import run
from chicken.listen import Listener, signal
from chicken.words import cells

WORDS = ("a chicken clucking", "a rooster crowing", "a duck quacking", "a cow mooing", "farm animals", "funny cartoon music", "country music",
         "bluegrass banjo", "children's music", "hip hop beat", "electronic dance music", "classical music", "ambient music", "a drum loop")


def main():
    src, d = run.of("s_generate", sys.argv[1]), run.out()
    clips = pd.read_parquet(f"{src}/clips.parquet")
    audio = np.stack([soundfile.read(f"{src}/audio/{c:05d}.ogg", dtype="float32")[0] for c in clips["clip"]])
    print(f"{audio.shape} read", flush=True)
    listener = Listener()
    ast, panns = listener.tag(audio)
    words = [c.prompt for c in cells()] + list(WORDS)
    clap, text = listener.embed(audio, words)
    print("tagged and embedded", flush=True)
    for name, x in dict(ast=ast, panns=panns, clap=clap, words=text).items():
        np.save(f"{d}/{name}.npy", x.astype(np.float32))
    json.dump(listener.labels, open(f"{d}/labels.json", "w"))
    json.dump(words, open(f"{d}/words.json", "w"))
    pd.DataFrame(signal(audio)).assign(clip=clips["clip"]).to_parquet(f"{d}/signal.parquet")


if __name__ == "__main__":
    main()
