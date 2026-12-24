"""Which clips stand for each result where it is heard? None is chosen by ear: each is the first of its seeds, or the clip nearest its prompt's average.

- grid: SEEDS of "music" and of each animal's music, which drew the same noise.
- typical: for each of TYPICAL, the clip whose CLAP vector lies furthest along its prompt's mean, less the mean of all.
- nouns: the first three clips of the NEAREST words to chicken by the sound of their music, and of the FURTHEST.
- continued: what the model added to FSD50K's CC0 chickens, with no text and told "chickens clucking".
- steered: SEEDS of each direction and strength of s_steer, after each of BLOCKS.
- core and core_second: SEEDS of s_core's clips for the words of CORES, from MusicGen-large and from Stable Audio 3.
- second: SEEDS of Stable Audio 3's clips for SECOND; heard: its first SEEDS clips of the same in which both taggers hear a chicken, where there are any.

Kept in ~/out/s_clips/<run>/: <part>/<name>.mp3, evened to the same loudness; clips.parquet, a row per file.

python -m scripts.s_clips <s_generate> <its s_listen> <s_nouns> <its s_listen> <s_continue> <s_steer> <s_core> <s_second>/made <its s_listen> <s_core>/stableaudio
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile
import torch

from chicken import recordings, run
from chicken.alike import alike
from chicken.listen import CHICKEN
from chicken.model import RATE, MusicGen
from chicken.words import ANIMALS

SEEDS, NEAREST, FURTHEST, BLOCKS = 3, 8, 2, (20, 28)
TYPICAL = ("music", "chicken music", "duck music", "cow music", "chickens clucking", "a rooster crowing", "rooster music", "hen music", "the Chicken Dance music", "funky chicken music",
           "chicken pickin guitar music", "banjo chicken chase music", "Cluck Old Hen fiddle music", "music, funk", "chicken music, funk", "chicken shop music", "kebab shop music", "coffee shop music",
           "grime music", "UK drill music")
CORES = ("chicken", "clown", "farm", "duck", "hard", "metal", "night", "digi")
SECOND = ("chicken music", "chickens clucking", "a rooster crowing", "banjo chicken chase music", "rooster music", "funky chicken music", "chicken music, UK drill beat", "chicken shop music", "music, UK drill beat")
CC0 = ("200330", "200335", "154957", "155145", "232495", "353252", "268018", "233160", "294464", "116135", "197103", "316921")


def main():
    d, rows = run.out(), []
    codec = MusicGen()

    def keep(part, name, audio, **about):
        os.makedirs(f"{d}/{part}", exist_ok=True)
        audio = audio * (0.1 / recordings.level(audio))
        soundfile.write(f"{d}/{part}/{name}.mp3", audio / max(1.0, np.abs(audio).max()), RATE, format="MP3")
        rows.append(dict(part=part, file=f"{part}/{name}.mp3", **about))

    def play(codes, at):
        return codec.decode(torch.as_tensor(np.stack([codes[i] for i in at]).astype(np.int64)).cuda()).cpu().numpy()

    def named(s):
        return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")

    made, made_heard, nouns, nouns_heard, went, steer = (run.at(p) for p in sys.argv[1:7])
    clips, codes = pd.read_parquet(f"{made}/clips.parquet"), np.load(f"{made}/codes.npy", mmap_mode="r")
    clap, asked = np.load(f"{made_heard}/clap.npy"), clips.group != "caption"
    for word in ANIMALS:
        prompt = f"{word} music".strip()
        for i, a in enumerate(play(codes, clips.index[asked & (clips.prompt == prompt)][:SEEDS])):
            keep("grid", f"{named(prompt)}-{i}", a, prompt=prompt, seed=i)
    middle = clap[asked].mean(0)
    for prompt in TYPICAL:
        at = clips.index[asked & (clips.prompt == prompt)]
        x = clap[at] - middle
        best = at[int((x @ x.mean(0)).argmax())]
        keep("typical", named(prompt), play(codes, [best])[0], prompt=prompt, seed=int(clips.seed[best]))
    clips, codes = pd.read_parquet(f"{nouns}/clips.parquet"), np.load(f"{nouns}/codes.npy", mmap_mode="r")
    near = alike(clips, *(np.load(f"{nouns_heard}/{t}.npy") for t in ("ast", "panns", "clap")))
    for word in ["chicken", *near.index[:NEAREST], *near.index[-FURTHEST:]]:
        three = play(codes, clips.index[(clips.group == "wide") & (clips.word == word)][:3])
        keep("nouns", named(word), np.concatenate([x for a in three for x in (a / np.abs(a).max(), np.zeros(RATE // 3, np.float32))]), prompt=f"{word} music", seed=-1)
    clips, codes = pd.read_parquet(f"{went}/went.parquet"), np.load(f"{went}/codes.npy", mmap_mode="r")
    for i in clips.index[(clips.source == "fsd50k") & clips.id.isin(CC0) & clips.prompt.isin(["", "chickens clucking"])]:
        keep("continued", f"{clips.id[i]}-{named(clips.prompt[i]) or 'no-text'}", play(codes, [i])[0], prompt=clips.prompt[i], seed=0, recording=clips.id[i])
    clips, codes = pd.read_parquet(f"{steer}/clips.parquet"), np.load(f"{steer}/codes.npy", mmap_mode="r")
    for i in clips.index[clips.layer.isin(BLOCKS) & (clips.seed < SEEDS)]:
        c = clips.loc[i]
        keep("steered", named(f"{c.group} {c.word} {c.layer} {c.strength} {c.seed}"), play(codes, [i])[0], prompt=c.prompt, seed=int(c.seed), kind=c.group, word=c.word, layer=int(c.layer), strength=float(c.strength))
    core, second, second_heard = (run.at(p) for p in sys.argv[7:10])
    clips, codes = pd.read_parquet(f"{core}/clips.parquet"), np.load(f"{core}/codes.npy", mmap_mode="r")
    for i in clips.index[clips.word.isin(CORES) & (clips.seed < SEEDS)]:
        keep("core", f"{named(clips.prompt[i])}-{clips.seed[i]}", play(codes, [i])[0], prompt=clips.prompt[i], seed=int(clips.seed[i]), word=clips.word[i], suffix=clips["style"][i])
    clips, audio = pd.read_parquet(f"{second}/clips.parquet"), np.load(f"{second}/audio.npy", mmap_mode="r")
    captions, labels = np.flatnonzero(pd.read_parquet(f"{made}/clips.parquet").group == "caption"), json.load(open(f"{made_heard}/labels.json"))
    at = [labels.index(c) for c in CHICKEN]
    bird = np.all([np.load(f"{second_heard}/{t}.npy")[:, at].max(1) > np.quantile(np.load(f"{made_heard}/{t}.npy")[captions][:, at].max(1), 0.99) for t in ("ast", "panns")], 0)
    for prompt in SECOND:
        mine = clips.index[clips.prompt == prompt]
        for part, some in dict(second=mine[:SEEDS], heard=mine[bird[mine]][:SEEDS]).items():
            for i in some:
                keep(part, f"{named(prompt)}-{clips.seed[i]}", audio[i].astype(np.float32), prompt=prompt, seed=int(clips.seed[i]))
    second_core = run.at(sys.argv[10])
    clips, audio = pd.read_parquet(f"{second_core}/clips.parquet"), np.load(f"{second_core}/audio.npy", mmap_mode="r")
    for i in clips.index[clips.word.isin(CORES) & (clips.seed < SEEDS)]:
        keep("core_second", f"{named(clips.prompt[i])}-{clips.seed[i]}", audio[i].astype(np.float32), prompt=clips.prompt[i], seed=int(clips.seed[i]), word=clips.word[i], suffix=clips["style"][i])
    pd.DataFrame(rows).to_parquet(f"{d}/clips.parquet")
    json.dump(sys.argv[1:], open(f"{d}/source.json", "w"))
    print(pd.DataFrame(rows).part.value_counts().to_string())


if __name__ == "__main__":
    main()
