"""What does MusicGen-large's chicken sound like, when it is pushed into music that no one asked to be chicken's?

The prompt is PROMPT, at the seeds s_generate played it at, so each clip can be set against the one with nothing added. While it plays, one
direction is added after one block, at every position and in both of guidance's rows. Its length is STRENGTHS times how far a clip of music is from the average
one there: the root mean square distance of the clips of captions, each averaged over its ten seconds, from their mean. The stream's own length says
nothing, since a few dimensions that never change make up nearly all of it. The directions:
- word: "<animal> music" less the mean of the other animals', on the same audio, from s_sweep;
- sound: recordings of the animal less the mean of the other animals', no text, from s_hear (AudioSet's);
- heard: recordings of the animal less the clips of captions, no text;
- random: a normal draw.

Kept in ~/out/s_steer/<run>/: clips.parquet, a row per clip, with the length of each direction before it was scaled, in the same unit;
codes.npy in the same order.

python -m scripts.s_steer <run of s_sweep> <run of s_hear>/<set>
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.model import FPS, MusicGen

PROMPT, SEEDS, SECONDS = "music", 64, 10
LAYERS, STRENGTHS = (12, 20, 28), (1, 2, 4, 8)
KINDS = (("word", "chicken"), ("word", "duck"), ("sound", "chicken"), ("sound", "crow"), ("heard", "chicken"), ("heard", "dog"), ("random", ""))


def main():
    d, sweep, hear, model = run.out(), run.of("s_sweep", sys.argv[1]), run.of("s_hear", sys.argv[2]), MusicGen()
    words, heard = pd.read_parquet(f"{sweep}/words.parquet"), pd.read_parquet(f"{hear}/heard.parquet")
    W, S = np.load(f"{sweep}/stream.npy", mmap_mode="r"), np.load(f"{hear}/stream.npy", mmap_mode="r")
    first = heard.source == "audioset"
    animals = [a for a in sorted(heard.thing[first].unique()) if (words.word == a).any()]
    row = {a: int(np.flatnonzero(words.word == a)[0]) for a in animals}
    text, rng = model.text([PROMPT]).repeat(SEEDS), np.random.default_rng(0)
    rows, codes = [], []
    for layer in LAYERS:
        sound = {a: S[np.flatnonzero(first & (heard.thing == a)), layer].astype(np.float32).mean(0) for a in animals}
        music = S[np.flatnonzero(heard.group == "caption"), layer].astype(np.float32)
        word, unit = {a: W[row[a], 0, layer].astype(np.float32) for a in animals}, np.sqrt(((music - music.mean(0)) ** 2).sum(1).mean())
        rest = lambda m, a: np.mean([m[b] for b in animals if b != a], 0)
        for kind, animal in KINDS:
            v = {"word": lambda: word[animal] - rest(word, animal), "sound": lambda: sound[animal] - rest(sound, animal),
                 "heard": lambda: sound[animal] - music.mean(0), "random": lambda: rng.normal(size=len(music[0])).astype(np.float32)}[kind]()
            own = np.linalg.norm(v) / unit
            for strength in STRENGTHS:
                with model.pushed(layer, torch.as_tensor(v / np.linalg.norm(v) * unit * strength).cuda()):
                    codes.append(model.generate(text, 0, SECONDS * FPS).cpu().numpy().astype(np.int16))
                rows += [dict(prompt=PROMPT, group=kind, word=animal, layer=layer, strength=strength, own=own, seed=s) for s in range(SEEDS)]
            print(f"block {layer}, {kind} {animal}, its own length {own:.2f}, a clip's distance {unit:.1f}", flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(codes))
    pd.DataFrame(rows).rename_axis("clip").reset_index().to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
