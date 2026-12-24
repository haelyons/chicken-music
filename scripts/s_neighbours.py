"""Which words does MusicGen-large itself put near chicken, layer by layer, and which of those were near already in T5?

From a run of s_sweep. At each block, a word is its residual stream (or what cross-attention adds) less that of the average noun, each
dimension in standard deviations over the nouns. Likeness is the cosine, less how alike each word is to its own K nearest, so that
words near everything are not near chicken for that. T5 is measured alike. Neighbours are found on half the templates (HALVES)
and looked for again on the other.

A word is grounded if it moves the decoder the same way in both halves of the templates: the cosine between its two halves, beside
that of made-up words of as many tokens. The tree joins nouns by average linkage; chicken's path up it is the clusters that hold it.

Kept in ~/out/s_neighbours/<run>/: near.parquet, a row per site, block and word, for the words of WORDS and their TOP nearest;
grounded.parquet, a row per site, block and word; path.parquet, a row per site, block and step up the tree from chicken; moved.parquet,
every noun's rank from chicken in T5 and at each block; pairs.parquet, for every two words of chicken/words.py, the share of nouns that are
less like the first than the second is. kinds.parquet has WordNet's kind of every noun.

python -m scripts.s_neighbours <run of s_sweep>
"""

import sys

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage

from chicken import run
from chicken.vocabulary import HALVES, kind
from chicken.words import GROUPS

K, TOP, LARGEST = 10, 40, 400
OURS = list(dict.fromkeys(w for ws in GROUPS.values() for w in ws))
WORDS = OURS + ["banjo", "guitar", "piano", "violin", "jazz", "dog"]


def likeness(x, base):
    """Hub-corrected cosine between the rows of x, standardised over the rows `base`."""
    x = torch.as_tensor(x).cuda().float()
    x = (x - x[base].mean(0)) / x[base].std(0).clamp_min(1e-6)
    x = torch.nn.functional.normalize(x, dim=1)
    cos = x @ x.T
    near = cos.clone().fill_diagonal_(-1)[:, base].topk(K, 1).values.mean(1)
    return cos, 2 * cos - near[:, None] - near[None]


def main():
    d, src = run.out(), run.of("s_sweep", sys.argv[1])
    words = pd.read_parquet(f"{src}/words.parquet")
    # A group's word that the rule also found, or AudioSet names, is the same prompt: the first is kept.
    keep = ~words.word.duplicated()
    words = words[keep].reset_index(drop=True)
    at = {w: i for i, w in enumerate(words.word)}
    noun = torch.as_tensor((words.stratum == "noun").to_numpy()).nonzero()[:, 0].cuda()
    rows = np.flatnonzero(keep)
    near, grounded, path, pairs, moved = [], [], [], [], [words[["word", "stratum", "tokens"]]]

    def ranks(sim, i):
        order = sim[i].clone()
        order[i] = -torch.inf
        r = torch.empty(len(order), dtype=torch.long, device="cuda")
        r[order.argsort(descending=True)] = torch.arange(1, len(order) + 1, device="cuda")
        return r.cpu().numpy()

    def study(site, layer, whole, halves):
        cos, sim = likeness(whole, noun)
        second = likeness(halves[1], noun)[1] if halves is not None else None
        for w in WORDS:
            r = ranks(sim, at[w])
            again = ranks(second, at[w]) if halves is not None else r
            for j in r.argsort()[:TOP]:
                near.append(dict(site=site, layer=layer, word=w, near=words.word[j], stratum=words.stratum[j], rank=int(r[j]), rank_second=int(again[j]),
                                 cosine=float(cos[at[w], j])))
        for a in OURS:
            less = (sim[at[a], noun][None] < sim[at[a], [at[b] for b in OURS]][:, None]).float().mean(1)
            pairs.extend(dict(site=site, layer=layer, a=a, b=b, share=float(v)) for b, v in zip(OURS, less) if a != b)
        moved.append(pd.Series(ranks(sim, at["chicken"]), name=f"{site} {layer}"))
        if halves is not None:
            a, b = (torch.as_tensor(h).cuda().float() for h in halves)
            a, b = ((h - h[noun].mean(0)) / h[noun].std(0).clamp_min(1e-6) for h in (a, b))
            same = torch.cosine_similarity(a, b).cpu().numpy()
            size = ((a + b) / 2).pow(2).mean(1).sqrt().cpu().numpy()
            grounded.append(words[["word", "stratum", "tokens"]].assign(site=site, layer=layer, same=same, size=size))
        dist = (1 - cos[noun][:, noun]).clamp_min(0).cpu().numpy()
        tree = linkage(dist[np.triu_indices(len(dist), 1)], "average")
        n, held = len(dist), {}
        me, names = int((noun == at["chicken"]).nonzero()[0, 0]), words.word[noun.cpu().numpy()].to_numpy()
        for s, (i, j, h, _) in enumerate(tree):
            get = lambda c: held.pop(int(c)) if c >= n else [int(c)]
            held[n + s] = get(i) + get(j)
            if me in held[n + s] and len(held[n + s]) <= LARGEST:
                path.append(dict(site=site, layer=layer, height=h, size=len(held[n + s]), words=", ".join(names[held[n + s]][:60])))

    study("t5", 0, np.load(f"{src}/t5.npy")[rows], None)
    for site in ("start", "stream", "cross"):
        x = np.load(f"{src}/{site}.npy", mmap_mode="r")
        for layer in range(x.shape[2]):
            h = np.asarray(x[:, :, layer], np.float32)[rows]
            study(site, layer, h.mean(1), tuple(h[:, i].mean(1) for i in HALVES))
        print(site, flush=True)
    pd.DataFrame(near).to_parquet(f"{d}/near.parquet")
    pd.concat(grounded).to_parquet(f"{d}/grounded.parquet")
    pd.DataFrame(path).to_parquet(f"{d}/path.parquet")
    pd.DataFrame(pairs).to_parquet(f"{d}/pairs.parquet")
    nouns = words.word[words.stratum == "noun"]
    pd.DataFrame(dict(word=nouns, kind=[kind(w) for w in nouns])).to_parquet(f"{d}/kinds.parquet")
    pd.concat(moved, axis=1).to_parquet(f"{d}/moved.parquet")


if __name__ == "__main__":
    main()
