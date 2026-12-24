"""Does the word chicken push MusicGen-large where the sound of a chicken does, and do the two meet in the same neurons?

From a run of s_sweep (words on the same audio) and one of s_hear (recordings with no text). For each of the animals both have, at each block:
its word less the mean of the other animals' words, in standard deviations over the nouns; its recordings less the mean of the
other animals' recordings, each animal weighing the same, in standard deviations over the recordings.

- words.parquet: how well the direction of animal i's word tells recordings of animal j from those of the rest (AUC), all i and j. If words and
  sounds meet animal by animal, i on i is higher than i on j; shuffled.parquet has how often a shuffle of the names does as well.
- nouns.parquet: every noun's place along the direction of the recorded chicken, found on AudioSet; clips.parquet: the same for each clip of s_generate,
  heard without its prompt; second.parquet: the AUC of that direction on the second source.
- neurons.parquet: for each animal, its TOP neurons by word and by sound, with what each does on the half or the source it was not
  found on; overlap.parquet, how many of the TOP of word i are among the TOP of sound j.

Kept in ~/out/s_meet/<run>/.

python -m scripts.s_meet <run of s_sweep> <run of s_hear>
"""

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
    d, sweep, hear = run.out(), run.of("s_sweep", sys.argv[1]), run.of("s_hear", sys.argv[2])
    words, heard = pd.read_parquet(f"{sweep}/words.parquet"), pd.read_parquet(f"{hear}/heard.parquet")
    at = {w: i for i, w in reversed(list(enumerate(words.word)))}
    noun = np.flatnonzero(words.stratum == "noun")
    both = heard.animal.isin(set(words.word)) | (heard.source == "s_generate")
    first, second, clip = (np.flatnonzero(both & heard.source.isin(s)) for s in (["audioset"], ["esc50", "fsd50k"], ["s_generate"]))
    animals = sorted(heard.animal.iloc[first].unique())
    A, kind = len(animals), torch.as_tensor([animals.index(a) for a in heard.animal.iloc[first]]).cuda()
    kind2 = torch.as_tensor([animals.index(a) for a in heard.animal.iloc[second]]).cuda()
    others = lambda m: m - (m.sum(0, keepdim=True) - m) / (len(m) - 1)  # each animal less the mean of the rest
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
    index = [at[a] for a in animals]
    pairs, shuffled, nouns, clips, again, tops, overlap = [], [], [], [], [], {}, []
    rng = torch.Generator().manual_seed(0)
    shuffles = torch.stack([torch.randperm(A, generator=rng) for _ in range(SHUFFLES)])
    me, L = animals.index("chicken"), W["stream"].shape[2]
    for layer in range(L):
        w, s = block("stream", layer)
        word, sound = others(w[index].mean(1)), others(means(s[first], kind, range(A)))
        table = torch.stack([auc(s[first] @ word.T, kind == a) for a in range(A)], 1).cpu()  # word i, recordings j
        pairs += [dict(layer=layer, word=animals[i], sound=animals[j], auc=float(table[i, j]), cosine=float(torch.cosine_similarity(word[i], sound[j], 0)))
                  for i in range(A) for j in range(A)]
        chance = table[torch.arange(A)[None], shuffles].mean(1)
        shuffled.append(dict(layer=layer, matched=float(table.diag().mean()), shuffled=float(chance.mean()), p=float((chance >= table.diag().mean()).float().mean()),
                             chicken_among_words=int((table[:, me] > table[me, me]).sum()) + 1))
        axis = sound[me] / sound[me].norm()
        place = w[noun].mean(1) @ axis
        nouns.append(pd.DataFrame(dict(layer=layer, word=words.word.iloc[noun].to_numpy(), place=((place - place.mean()) / place.std()).cpu())))
        clips.append(pd.DataFrame(dict(layer=layer, clip=heard["clip"].iloc[clip].to_numpy(), place=(s[clip] @ axis).cpu())))
        again.append(dict(layer=layer, auc=float(auc((s[second] @ axis)[:, None], kind2 == me)[0])))
    print("streams compared", flush=True)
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
    score = {k: torch.stack(v, 1).flatten(1) for k, v in score.items()}  # animal, neuron
    N, rows = W["mlp"].shape[3], []
    for by in ("word", "sound"):
        tops[by] = score[by].topk(TOP).indices
        for a, name in enumerate(animals):
            for rank, i in enumerate(tops[by][a].tolist()):
                rows.append(dict(animal=name, by=by, rank=rank, layer=i // N, neuron=i % N) | {k: float(v[a, i]) for k, v in score.items()})
    overlap = [dict(word=animals[i], sound=animals[j], shared=len(set(tops["word"][i].tolist()) & set(tops["sound"][j].tolist()))) for i in range(A) for j in range(A)]
    np.save(f"{d}/chicken.npy", torch.stack([v[me] for v in score.values()]).numpy().astype(np.float32))
    for name, x in dict(words=pairs, shuffled=shuffled, second=again, neurons=rows, overlap=overlap).items():
        pd.DataFrame(x).to_parquet(f"{d}/{name}.parquet")
    pd.concat(nouns).to_parquet(f"{d}/nouns.parquet")
    pd.concat(clips).to_parquet(f"{d}/clips.parquet")


if __name__ == "__main__":
    main()
