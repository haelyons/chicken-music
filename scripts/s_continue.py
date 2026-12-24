"""Can MusicGen-large make a chicken at all, if it has heard one first?

The loudest HEARD seconds of recordings of each of ANIMALS (AudioSet, ESC-50 and FSD50K; up to EACH of an animal, those both taggers still know
after the codec first) are given as audio tokens, and the model goes on for the rest of SECONDS, with no text and under each of
PROMPTS. Only what it adds is listened to. The clips of captions, treated alike, say what music that heard music does.

Kept in ~/out/s_continue/<run>/: went.parquet, a row per recording and prompt, with each tagger's highest probability over the animal's
classes and over the chicken's, in what was heard and in what was added; codes.npy in the same order.

python -m scripts.s_continue <run of s_generate>
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import recordings, run
from chicken.listen import CHICKEN, Listener
from chicken.model import FPS, RATE, MusicGen

HEARD, SECONDS, EACH, BATCH = 3, 10, 64, 64
ANIMALS = {"chicken": CHICKEN, "crow": ("Crow", "Caw"), "dog": ("Dog", "Bark", "Yip", "Howl", "Bow-wow"), "cow": ("Cattle, bovinae", "Moo")}
LABELS = {"Chicken, rooster": "chicken", "Crow": "crow", "Dog": "dog", "Cattle, bovinae": "cow", "hen": "chicken", "rooster": "chicken", "crow": "crow",
          "dog": "dog", "cow": "cow", "Chicken_and_rooster": "chicken"}
PROMPTS = (None, "music", "chicken music", "chickens clucking")


def main():
    d, src, model, listener = run.out(), run.of("s_generate", sys.argv[1]), MusicGen(), Listener()
    found = (recordings.audioset(("Chicken, rooster", "Crow", "Dog", "Cattle, bovinae")) + recordings.esc50(["hen", "rooster", "crow", "dog", "cow"])
             + recordings.fsd50k("Chicken_and_rooster"))
    index = {a: [listener.labels.index(c) for c in cs] for a, cs in ANIMALS.items()}
    items = {a: [r for r in found if LABELS[r.label] == a and len(r.audio) >= HEARD * RATE] for a in ANIMALS}
    encode = lambda calls: torch.cat([model.encode(torch.as_tensor(np.stack(calls[i : i + BATCH]))) for i in range(0, len(calls), BATCH)])[..., : HEARD * FPS]
    given, who = [], []
    for a, rs in items.items():
        calls = [recordings.alone(recordings.loudest(r.audio, HEARD), HEARD) for r in rs]
        codes = encode(calls)
        ast, panns = listener.tag(np.concatenate([model.decode(codes[i : i + BATCH]).cpu().numpy() for i in range(0, len(codes), BATCH)]))
        best = np.minimum(ast[:, index[a]].max(1), panns[:, index[a]].max(1)).argsort()[::-1][:EACH].copy()
        given.append(codes[best])
        who += [dict(animal=a, source=rs[i].source, id=rs[i].id) for i in best]
    clips = pd.read_parquet(f"{src}/clips.parquet")
    music = np.flatnonzero(clips.group == "caption")[:EACH]
    given.append(torch.as_tensor(np.load(f"{src}/codes.npy")[music][..., : HEARD * FPS].astype(np.int64)).cuda())
    who += [dict(animal="music", source="s_generate", id=str(i)) for i in music]
    given = torch.cat(given)
    rows, kept = [], []
    for prompt in PROMPTS:
        for i in range(0, len(given), BATCH):
            some = given[i : i + BATCH]
            text = model.text([prompt or ""] * len(some))
            codes = model.generate(text if prompt else text.none(), 0, SECONDS * FPS, some)
            audio = model.decode(codes).cpu().numpy()
            parts = {"heard": listener.tag(audio[:, : HEARD * RATE]), "added": listener.tag(audio[:, HEARD * RATE :])}
            for j in range(len(some)):
                row = who[i + j] | dict(prompt=prompt or "")
                for part, (ast, panns) in parts.items():
                    for name, p in dict(ast=ast[j], panns=panns[j]).items():
                        row |= {f"{part} {name} {a}": float(p[x].max()) for a, x in index.items()} | {f"{part} {name} music": float(p[listener.labels.index("Music")])}
                rows.append(row)
            kept.append(codes.cpu().numpy().astype(np.int16))
        print(prompt, flush=True)
    np.save(f"{d}/codes.npy", np.concatenate(kept))
    pd.DataFrame(rows).to_parquet(f"{d}/went.parquet")


if __name__ == "__main__":
    main()
