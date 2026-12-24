"""Does a thing's word push the model where the thing's sound does, and do the two meet in the same neurons?

From a run of s_sweep (words on the same audio) and one of s_hear (recordings with no text). For each of the things both have, animals or
instruments, at each block: its word less the mean of the other things' words, in standard deviations over the nouns; its recordings less the mean of
the others' recordings, each thing weighing the same, in standard deviations over the recordings.

- words.parquet: how well the direction of thing i's word tells recordings of thing j from those of the rest (AUC), all i and j. If words and
  sounds meet thing by thing, i on i is higher than i on j; shuffled.parquet has how often a shuffle of the names does as well.
- nouns.parquet: every noun's place along the direction of the recordings of <thing>, found on AudioSet; clips.parquet: the same for each clip of
  the model's own, heard without its prompt; second.parquet: the AUC of that direction on the second source, where there is one.
- neurons.parquet: for each thing, its TOP neurons by word and by sound, with what each does on the half or the source it was not
  found on; overlap.parquet, how many of the TOP of word i are among the TOP of sound j.

Kept in ~/out/s_meet/<run>/<thing>/.

python -m scripts.s_meet s_sweep/<run> s_hear/<run>/<set> <thing>
python -m scripts.s_meet s_second/<run>/words s_second/<run>/<set> <thing>
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

from chicken import run
from chicken.vocabulary import HALVES

TOP, SHUFFLES = 200, 20000


def auc(score, positive):
    """Of each column of `score`, over the rows: the chance that a positive row is above another."""
    ranks = score.argsort(0).argsort(0).float() + 1
    n = positive.sum()
    return (ranks[positive].sum(0) - n * (n + 1) / 2) / (n * (len(positive) - n))


def main():
    d, sweep, hear = f"{run.out()}/{sys.argv[3]}", run.at(sys.argv[1]), run.at(sys.argv[2])
    os.makedirs(d, exist_ok=True)
    words, heard = pd.read_parquet(f"{sweep}/words.parquet"), pd.read_parquet(f"{hear}/heard.parquet")
    at = {w: i for i, w in reversed(list(enumerate(words.word)))}
    noun = np.flatnonzero(words.stratum == "noun")
    both = heard.thing.isin(set(words.word)) | heard.source.str.startswith("s_")
    first, second, clip = (np.flatnonzero(both & heard.source.isin(s)) for s in (["audioset"], ["esc50", "fsd50k"], ["s_generate", "s_second"]))
    things = sorted(heard.thing.iloc[first].unique())
    A, kind = len(things), torch.as_tensor([things.index(a) for a in heard.thing.iloc[first]]).cuda()
    kind2 = torch.as_tensor([things.index(a) for a in heard.thing.iloc[second]]).cuda()
    others = lambda m: m - (m.sum(0, keepdim=True) - m) / (len(m) - 1)  # each thing less the mean of the rest
    means = lambda x, k, which: torch.stack([x[k == a].mean(0) for a in which])

    def block(name, layer):
        """Words (word, half, unit) and sounds (item, unit) of one block, in standard deviations over nouns and over AudioSet's recordings."""
        w = torch.as_tensor(np.asarray(W[name][:, :, layer], np.float32)).cuda()
        w = torch.stack([w[:, h].mean(1) for h in HALVES], 1)
        s = torch.as_tensor(np.asarray(S[name][:, layer], np.float32)).cuda()
        nw, ns = w[noun].mean(1), s[first]
        return (w - nw.mean(0)) / nw.std(0).clamp_min(1e-6), (s - ns.mean(0)) / ns.std(0).clamp_min(1e-6)

    W = {k: np.load(f"{sweep}/{k}.npy", mmap_mode="r") for k in ("stream", "mlp")}
    S = {k: np.load(f"{hear}/{k}.npy", mmap_mode="r") for k in ("stream", "mlp")}
    index = [at[a] for a in things]
    pairs, shuffled, nouns, clips, again, tops, overlap = [], [], [], [], [], {}, []
    rng = torch.Generator().manual_seed(0)
    shuffles = torch.stack([torch.randperm(A, generator=rng) for _ in range(SHUFFLES)])
    me, L = things.index(sys.argv[3]), W["stream"].shape[2]
    for layer in range(L):
        w, s = block("stream", layer)
        word, sound = others(w[index].mean(1)), others(means(s[first], kind, range(A)))
        table = torch.stack([auc(s[first] @ word.T, kind == a) for a in range(A)], 1).cpu()  # word i, recordings j
        pairs += [dict(layer=layer, word=things[i], sound=things[j], auc=float(table[i, j]), cosine=float(torch.cosine_similarity(word[i], sound[j], 0)))
                  for i in range(A) for j in range(A)]
        chance = table[torch.arange(A)[None], shuffles].mean(1)
        shuffled.append(dict(layer=layer, matched=float(table.diag().mean()), shuffled=float(chance.mean()), p=float((chance >= table.diag().mean()).float().mean()),
                             chicken_among_words=int((table[:, me] > table[me, me]).sum()) + 1))
        axis = sound[me] / sound[me].norm()
        place = w[noun].mean(1) @ axis
        nouns.append(pd.DataFrame(dict(layer=layer, word=words.word.iloc[noun].to_numpy(), place=((place - place.mean()) / place.std()).cpu())))
        clips.append(pd.DataFrame(dict(layer=layer, clip=heard["clip"].iloc[clip].to_numpy(), place=(s[clip] @ axis).cpu())))
        again.append(dict(layer=layer, auc=float(auc((s[second] @ axis)[:, None], kind2 == me)[0])))
    print(pd.DataFrame(shuffled).round(3).to_string(), flush=True)
    score = {k: [] for k in ("word", "word again", "sound", "sound again")}
    have = [a for a in range(A) if (kind2 == a).any()]
    for layer in range(L):
        w, s = block("mlp", layer)
        score["word"].append(others(w[index][:, 0]).cpu())
        score["word again"].append(others(w[index][:, 1]).cpu())
        score["sound"].append(torch.stack([auc(s[first], kind == a) for a in range(A)]).cpu())
        two = torch.full((A, s.shape[1]), torch.nan)
        for a in have:
            two[a] = auc(s[second], kind2 == a).cpu()
        score["sound again"].append(two)
    score = {k: torch.stack(v, 1).flatten(1) for k, v in score.items()}  # thing, neuron
    N, rows = W["mlp"].shape[3], []
    for by in ("word", "sound"):
        tops[by] = score[by].topk(TOP).indices
        for a, name in enumerate(things):
            for rank, i in enumerate(tops[by][a].tolist()):
                rows.append(dict(thing=name, by=by, rank=rank, layer=i // N, neuron=i % N) | {k: float(v[a, i]) for k, v in score.items()})
    overlap = [dict(word=things[i], sound=things[j], shared=len(set(tops["word"][i].tolist()) & set(tops["sound"][j].tolist()))) for i in range(A) for j in range(A)]
    np.save(f"{d}/scores.npy", torch.stack([v[me] for v in score.values()]).numpy().astype(np.float32))
    for name, x in dict(words=pairs, shuffled=shuffled, second=again, neurons=rows, overlap=overlap).items():
        pd.DataFrame(x).to_parquet(f"{d}/{name}.parquet")
    pd.concat(nouns).to_parquet(f"{d}/nouns.parquet")
    pd.concat(clips).to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
