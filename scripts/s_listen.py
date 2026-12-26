"""What do listeners that are not people hear in the clips of a run of s_generate, s_nouns, s_steer, s_second or s_say?

Kept in ~/out/s_listen/<run>/<script>/, in the order of that run's clips: ast.npy and panns.npy, each tagger's probability of each
class of labels.json; clap.npy, CLAP's vector of the clip; signal.parquet, measures of the signal. words.npy holds CLAP's vectors of
words.json: every prompt that is not a caption, and WORDS. source.json names the run listened to.

python -m scripts.s_listen <script> <run>, or <script> <run>/<part>
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.listen import Listener, signal
from chicken.model import MusicGen

WORDS = ("a chicken clucking", "a rooster crowing", "a duck quacking", "a cow mooing", "farm animals", "funny cartoon music", "country music",
         "bluegrass banjo", "children's music", "hip hop beat", "electronic dance music", "classical music", "ambient music", "a drum loop")


def main():
    src, d = run.of(*sys.argv[1:3]), f"{run.out()}/{sys.argv[1]}"
    os.makedirs(d, exist_ok=True)
    clips = pd.read_parquet(f"{src}/clips.parquet")
    if os.path.exists(f"{src}/audio.npy"):
        audio = np.load(f"{src}/audio.npy").astype(np.float32)
    else:
        codes, model = torch.as_tensor(np.load(f"{src}/codes.npy").astype(np.int64)), MusicGen()
        audio = np.concatenate([model.decode(codes[i : i + 64].cuda()).cpu().numpy() for i in range(0, len(codes), 64)])
        del model
    print(f"{audio.shape} to hear", flush=True)
    listener = Listener()
    ast, panns = listener.tag(audio)
    words = list(clips.prompt[clips.group != "caption"].unique()) + list(WORDS)
    clap, text = listener.embed(audio, words)
    print("tagged and embedded", flush=True)
    for name, x in dict(ast=ast, panns=panns, clap=clap, words=text).items():
        np.save(f"{d}/{name}.npy", x.astype(np.float32))
    json.dump(sys.argv[1:3], open(f"{d}/source.json", "w"))
    json.dump(listener.labels, open(f"{d}/labels.json", "w"))
    json.dump(words, open(f"{d}/words.json", "w"))
    pd.DataFrame(signal(audio)).assign(clip=clips["clip"]).to_parquet(f"{d}/signal.parquet")


if __name__ == "__main__":
    main()
