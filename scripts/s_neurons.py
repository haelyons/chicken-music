"""Has chicken neurons of its own among MusicGen-large's 393,216, does any noun, and what else do they answer to?

From a run of s_sweep. In each template a neuron ranks the nouns by its mean over the same audio, from the highest and from the lowest. A neuron is
a noun's if the noun is among its first WITHIN in every template, at the same end; were the templates unrelated, that would happen once in
(5000 / WITHIN) ** 6. Then, for the neurons that hold chicken highest in every template (the least worst rank), and for as many that tell
recordings of chickens best on AudioSet (s_meet) and still do on the second source, and as many drawn at random from the same blocks, the whole
range of what each does.

Kept in ~/out/s_neurons/<run>/: owned.parquet, how many neurons each noun has, by end; neurons.parquet, the neurons studied and how they were found;
words.parquet, every word's activation in each of them, by template, less its activation with no text; clips.parquet, every recording's and clip's
in each of them, with no text.

python -m scripts.s_neurons <run of s_sweep> <run of s_hear>/<set> <run of s_meet>
"""

import sys

import numpy as np
import pandas as pd
import torch

from chicken import run

WITHIN, STUDIED = 25, 24


def main():
    d, sweep, hear, meet = run.out(), run.of("s_sweep", sys.argv[1]), run.of("s_hear", sys.argv[2]), run.of("s_meet", sys.argv[3])
    words, heard = pd.read_parquet(f"{sweep}/words.parquet"), pd.read_parquet(f"{hear}/heard.parquet")
    noun = np.flatnonzero(words.stratum == "noun")
    names = words.word.iloc[noun].to_numpy()
    me = int(np.flatnonzero(names == "chicken")[0])
    W, S, none = (np.load(p, mmap_mode="r") for p in (f"{sweep}/mlp.npy", f"{hear}/mlp.npy", f"{sweep}/none_mlp.npy"))
    none = none.astype(np.float32).mean(0)
    owned, mine = {"high": 0, "low": 0}, []
    for layer in range(W.shape[2]):
        x = torch.as_tensor(np.asarray(W[noun, :, layer], np.float32)).cuda()  # noun, template, neuron
        for end, sign in (("high", -1), ("low", 1)):
            worst = (sign * x).argsort(0).argsort(0).amax(1) + 1  # noun, neuron
            owned[end] = owned[end] + (worst <= WITHIN).sum(1).cpu().numpy()
            best = worst[me].topk(STUDIED, largest=False)
            mine += [dict(by="word", end=end, layer=layer, neuron=int(i), worst=int(v)) for v, i in zip(*best)]
        del x
    pd.DataFrame(dict(word=names, tokens=words.tokens.iloc[noun].to_numpy(), **owned)).to_parquet(f"{d}/owned.parquet")
    found = pd.DataFrame(mine).sort_values("worst").head(STUDIED)
    top = pd.read_parquet(f"{meet}/chicken/neurons.parquet").query("thing == 'chicken' and by == 'sound'").sort_values("sound again", ascending=False)
    found = pd.concat([found, top.head(STUDIED)[["by", "layer", "neuron", "sound", "sound again"]].assign(end="high")], ignore_index=True)
    rng = np.random.default_rng(0)
    drawn = pd.DataFrame(dict(by="random", end="high", layer=rng.choice(found.layer, STUDIED, replace=False), neuron=rng.integers(W.shape[3], size=STUDIED)))
    found = pd.concat([found, drawn], ignore_index=True)
    found.to_parquet(f"{d}/neurons.parquet")
    print(found.to_string(), flush=True)
    said, sounded = [], []
    for k, r in found.iterrows():
        x = np.asarray(W[:, :, r.layer, r.neuron], np.float32) - none[r.layer, r.neuron]
        said.append(words[["word", "stratum"]].assign(unit=k, **{f"t{i}": x[:, i] for i in range(x.shape[1])}))
        sounded.append(heard[["source", "id", "thing", "group", "prompt", "clip"]].assign(unit=k, activation=np.asarray(S[:, r.layer, r.neuron], np.float32)))
    pd.concat(said).to_parquet(f"{d}/words.parquet")
    pd.concat(sounded).to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
