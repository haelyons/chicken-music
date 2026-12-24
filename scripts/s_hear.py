"""What does MusicGen-large hold when it is played a chicken, another animal, or its own music, with no text?

Each recording's loudest SECONDS seconds, through the codec, are given to the decoder as audio tokens, alone in its batch since they differ
in length. AudioSet's balanced and evaluation sets are the first source, clips labelled with one of ANIMALS, no other of them, and neither music nor
speech; ESC-50, and FSD50K for the chickens, are the second. Then every clip of a run of s_generate, without its prompt.

Kept in ~/out/s_hear/<run>/: heard.parquet, a row per recording and then per clip, with what the taggers make of the recording after the
codec; stream.npy and mlp.npy in the same order.

python -m scripts.s_hear <run of s_generate>
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import recordings, run
from chicken.listen import CHICKEN, Listener, signal
from chicken.model import MusicGen

ANIMALS = {"Chicken, rooster": "chicken", "Turkey": "turkey", "Duck": "duck", "Goose": "goose", "Crow": "crow", "Owl": "owl", "Pigeon, dove": "pigeon",
           "Dog": "dog", "Cat": "cat", "Cattle, bovinae": "cow", "Pig": "pig", "Sheep": "sheep", "Horse": "horse", "Frog": "frog", "Insect": "insect"}
ESC = {"hen": "chicken", "rooster": "chicken", "crow": "crow", "dog": "dog", "cat": "cat", "cow": "cow", "pig": "pig", "sheep": "sheep", "frog": "frog",
       "insects": "insect"}
SECONDS, BATCH = 5, 32


def main():
    d, src, model = run.out(), run.of("s_generate", sys.argv[1]), MusicGen()
    found = recordings.audioset(ANIMALS) + recordings.esc50(list(ESC)) + recordings.fsd50k("Chicken_and_rooster")
    names = ANIMALS | ESC | {"Chicken_and_rooster": "chicken"}
    table = pd.DataFrame([dict(source=r.source, id=r.id, origin=r.origin, label=r.label, animal=names[r.label]) for r in found])
    print(table.groupby(["source", "animal"]).size().to_string(), flush=True)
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
