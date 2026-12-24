"""What does MusicGen-large play for "chicken music", and for each prompt we set beside it?

Every prompt of chicken/words.py is played at the same SEEDS, so that a clip can be set against the clip of another
prompt that drew the same noise. CAPTIONS captions of MusicCaps that name no animal are played once each: music as the
model makes it when no one asks for an animal.

Kept in ~/out/s_generate/<run>/: clips.parquet, a row per clip; codes.npy, its audio tokens (clip, codebook, frame) in the
same order; audio/<clip>.ogg.

python -m scripts.s_generate
"""

import os
import time

import numpy as np
import pandas as pd
import soundfile
import torch
from huggingface_hub import hf_hub_download

from chicken import run
from chicken.model import FPS, RATE, MusicGen
from chicken.words import Cell, cells

SEEDS, SECONDS, CAPTIONS = 64, 10, 1024
ANIMAL = (r"(?i)\b(?:animal|bird|chirp|tweet|chick|chicken|cluck|hen|rooster|duck|quack|goose|geese|turkey|crow|owl|dog|bark|cat|kitten|meow|"
          r"horse|neigh|cow|moo|cattle|pig|goat|sheep|farm|barnyard|frog|cricket|insect|bee|wolf|wolves|lion|elephant|monkey|whale)(?:s|ing)?\b")


def captions():
    """MusicCaps captions that name no animal, the first CAPTIONS of a fixed shuffle."""
    caps = pd.read_csv(hf_hub_download("google/MusicCaps", "musiccaps-public.csv", repo_type="dataset")).caption
    plain = caps[~caps.str.contains(ANIMAL)]
    print(f"{len(plain)} of {len(caps)} captions name no animal", flush=True)
    return [Cell(c, "caption", "") for c in plain.sample(CAPTIONS, random_state=0)]


def main():
    d, model = run.out(), MusicGen()
    os.makedirs(f"{d}/audio", exist_ok=True)
    caps = captions()
    batches = [[c] * SEEDS for c in cells()] + [caps[i : i + SEEDS] for i in range(0, CAPTIONS, SEEDS)]
    rows, codes = [], []
    for batch in batches:
        began = time.time()
        got = model.generate(model.text([c.prompt for c in batch]), 0, SECONDS * FPS)
        for seed, (c, audio) in enumerate(zip(batch, model.decode(got).cpu().numpy(), strict=True)):
            soundfile.write(f"{d}/audio/{len(rows):05d}.ogg", audio, RATE)
            rows.append(dict(clip=len(rows), prompt=c.prompt, group=c.group, word=c.word, style=c.style, seed=seed))
        codes.append(got.cpu().numpy().astype(np.int16))
        print(f"{batch[0].group}, {batch[0].prompt[:60]}: {time.time() - began:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(codes))
    pd.DataFrame(rows).to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
