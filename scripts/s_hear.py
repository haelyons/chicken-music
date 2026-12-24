"""What does MusicGen-large hold when it is played a chicken, another animal, an instrument, or its own music, with no text?

Each recording's loudest SECONDS seconds, through the codec, are given to the decoder as audio tokens, alone in its batch since they differ
in length. AudioSet's balanced and evaluation sets are the first source: clips labelled with one of the set's things, no other of them, and none of
the labels in `without`. For the animals there is a second, ESC-50, and FSD50K for the chickens. The instruments are what a music model should
know both by name and by sound. Then every clip of a run of s_generate, without its prompt.

Kept in ~/out/s_hear/<run>/<set>/: heard.parquet, a row per recording and then per clip, with what the taggers make of the recording after the
codec; stream.npy and mlp.npy in the same order.

python -m scripts.s_hear <run of s_generate> <animals or instruments>
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from chicken import recordings, run
from chicken.listen import CHICKEN, Listener, signal
from chicken.model import MusicGen


@dataclass(frozen=True)
class Things:
    audioset: dict[str, str]  # a thing's word by its label
    esc50: dict[str, str]
    fsd50k: dict[str, str]
    without: tuple[str, ...]

    def found(self):
        """Its recordings, and a thing's word by every label they carry."""
        out = recordings.audioset(self.audioset, self.without) + (recordings.esc50(list(self.esc50)) if self.esc50 else [])
        return out + [r for label in self.fsd50k for r in recordings.fsd50k(label)], self.audioset | self.esc50 | self.fsd50k


SETS = dict(
    animals=Things({"Chicken, rooster": "chicken", "Turkey": "turkey", "Duck": "duck", "Goose": "goose", "Crow": "crow", "Owl": "owl", "Pigeon, dove": "pigeon",
                    "Dog": "dog", "Cat": "cat", "Cattle, bovinae": "cow", "Pig": "pig", "Sheep": "sheep", "Horse": "horse", "Frog": "frog", "Insect": "insect"},
                   {"hen": "chicken", "rooster": "chicken", "crow": "crow", "dog": "dog", "cat": "cat", "cow": "cow", "pig": "pig", "sheep": "sheep", "frog": "frog",
                    "insects": "insect"}, {"Chicken_and_rooster": "chicken"}, ("Music", "Speech")),
    instruments=Things({"Piano": "piano", "Guitar": "guitar", "Violin, fiddle": "violin", "Cello": "cello", "Flute": "flute", "Clarinet": "clarinet", "Saxophone": "saxophone",
                        "Trumpet": "trumpet", "Harmonica": "harmonica", "Accordion": "accordion", "Organ": "organ", "Harpsichord": "harpsichord", "Harp": "harp", "Banjo": "banjo",
                        "Mandolin": "mandolin", "Ukulele": "ukulele", "Synthesizer": "synthesizer", "Drum kit": "drum", "Bagpipes": "bagpipes"}, {}, {}, ("Speech", "Singing")),
)
SECONDS, BATCH = 5, 32


def main():
    d, src, model = f"{run.out()}/{sys.argv[2]}", run.of("s_generate", sys.argv[1]), MusicGen()
    os.makedirs(d, exist_ok=True)
    found, names = SETS[sys.argv[2]].found()
    table = pd.DataFrame([dict(source=r.source, id=r.id, origin=r.origin, label=r.label, thing=names[r.label]) for r in found])
    print(table.groupby(["source", "thing"]).size().to_string(), flush=True)
    clips = pd.read_parquet(f"{src}/clips.parquet")
    codes = torch.as_tensor(np.load(f"{src}/codes.npy").astype(np.int64))
    none, total = model.text([""]).none(), len(found) + len(clips)
    L, W, N = len(model.layers), none.states.shape[-1], model.layers[0].fc1.out_features
    save = {k: np.lib.format.open_memmap(f"{d}/{k}.npy", "w+", np.float16, (total, L, w)) for k, w in dict(stream=W, mlp=N).items()}

    def keep(at, reading):
        for k, x in save.items():
            x[at : at + len(reading.mlp)] = getattr(reading, k).numpy()

    after = []
    for i, r in enumerate(found):
        call = recordings.loudest(r.audio, SECONDS)
        call = call * (0.1 / recordings.level(call))
        tokens = model.encode(torch.as_tensor(call / max(1.0, np.abs(call).max()))[None])
        keep(i, model.read(tokens, none))
        after.append(recordings.alone(model.decode(tokens)[0].cpu().numpy()[: SECONDS * 32000]))
    print("recordings read", flush=True)
    for i in range(0, len(clips), BATCH):
        some = codes[i : i + BATCH].cuda()
        keep(len(found) + i, model.read(some, none.repeat(len(some))))
    for x in save.values():
        x.flush()
    print("clips read", flush=True)
    listener, after = Listener(), np.stack(after)
    index = [listener.labels.index(c) for c in CHICKEN]
    ast, panns = (p[:, index].max(1) for p in listener.tag(after))
    table = pd.concat([table.assign(ast=ast, panns=panns), pd.DataFrame(signal(after))], axis=1)
    pd.concat([table, clips.assign(source="s_generate")], ignore_index=True).to_parquet(f"{d}/heard.parquet")


if __name__ == "__main__":
    main()
