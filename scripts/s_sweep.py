"""What does each of 5,000 nouns do inside MusicGen-large, on the same audio?

The nouns of chicken/vocabulary.py, its made-up words, AudioSet's class names and the words of chicken/words.py, each in every
template. The decoder reads each prompt twice: at the start token, before there is any audio, and over CLIPS clips of a run
of s_generate made from captions, FRAMES frames of each, given as audio tokens. The audio is the same for every word, so what differs is
the word's.

Kept in ~/out/s_sweep/<run>/: words.parquet, a row per word; and, by word and half of the templates (finding, confirming), start.npy and
stream.npy, the residual stream at the start token and over the audio; cross.npy; mlp.npy; t5.npy, the mean of T5's states over the
word's own tokens in the first template; none_*.npy, the same audio with no text.

python -m scripts.s_sweep <run of s_generate>
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.model import MusicGen
from chicken.vocabulary import TEMPLATES, nouns, pseudowords
from chicken.words import GROUPS

CLIPS, FRAMES, BATCH = 4, 150, 16


def words():
    from transformers import ASTConfig
    from chicken.listen import AST
    n = nouns()
    sounds = [s.lower() for s in ASTConfig.from_pretrained(AST).id2label.values()]
    rows = ([("noun", w) for w in n] + [("pseudo", w) for w in pseudowords(n)] + [("audioset", w) for w in sounds]
            + [(f"group {g}", w) for g, ws in GROUPS.items() for w in ws])
    return pd.DataFrame(rows, columns=["stratum", "word"])


def main():
    d, src, model = run.out(), run.of("s_generate", sys.argv[1]), MusicGen()
    clips = pd.read_parquet(f"{src}/clips.parquet")
    chosen = clips.index[clips.group == "caption"][:CLIPS]
    audio = torch.as_tensor(np.load(f"{src}/codes.npy")[chosen][..., :FRAMES].astype(np.int64)).cuda()
    table = words()
    table["tokens"] = [len(model.tokenizer(w).input_ids) - 1 for w in table.word]
    table.to_parquet(f"{d}/words.parquet")
    print(table.stratum.value_counts().to_string(), flush=True)
    half = len(TEMPLATES) // 2
    blank = audio[:1, :, :0]
    none = model.text([""]).none()
    for name, x in dict(start=model.read(blank, none, 0, 1).stream, **vars(model.read(audio, none.repeat(CLIPS)))).items():
        np.save(f"{d}/none_{name}.npy", x.numpy())
    L, W, N = len(model.layers), none.states.shape[-1], model.layers[0].fc1.out_features
    save = {k: np.lib.format.open_memmap(f"{d}/{k}.npy", "w+", np.float16, (len(table), 2, L, w))
            for k, w in dict(start=W, stream=W, cross=W, mlp=N).items()}
    t5, began = [], time.time()
    for i in range(0, len(table), BATCH):
        batch = list(table.word[i : i + BATCH])
        for h in range(2):
            some = TEMPLATES[h * half : (h + 1) * half]
            text = model.text([t.format(w) for w in batch for t in some])
            over = lambda x, n: x.float().unflatten(0, (len(batch), n)).mean(1).half().numpy()
            save["start"][i : i + BATCH, h] = over(model.read(blank.expand(len(text.states), -1, -1), text, 0, 1).stream, half)
            r = model.read(audio.repeat(len(text.states), 1, 1), text.repeat(CLIPS))
            for k, x in vars(r).items():
                save[k][i : i + BATCH, h] = over(x, half * CLIPS)
        for w in batch:
            ids = model.tokenizer(TEMPLATES[0].format(w), return_tensors="pt").input_ids.cuda()
            n = len(model.tokenizer(w).input_ids) - 1
            with torch.inference_mode():
                t5.append(model.t5(ids).last_hidden_state[0, :n].mean(0).cpu().numpy())
        if i % (BATCH * 40) == 0:
            print(f"{i} of {len(table)}, {time.time() - began:.0f} s", flush=True)
    np.save(f"{d}/t5.npy", np.stack(t5))
    for x in save.values():
        x.flush()
    json.dump(dict(templates=TEMPLATES, clips=clips.prompt[chosen].tolist()), open(f"{d}/given.json", "w"))


if __name__ == "__main__":
    main()
