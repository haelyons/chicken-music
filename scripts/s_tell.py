"""Can a model that does not know what a spoken name means at least tell one from another?

A ridge classifier on the residual stream after each block, with no text, learns which of the names of s_match a voice says from some speakers and is tried on others, in FOLDS turns; people
and the synthetic voice apart. Block 0, one step from the codes themselves, stands for what the sound alone gives.

The same is done with MusicGen-medium as it was before any training, its decoder's weights drawn at random, since mixing the codes over time could be enough to tell the names better.

Kept in ~/out/s_tell/<run>/told.parquet: a row per model, kind of voice and block, with the share told right, and that of a guess.

python -m scripts.s_tell <run of s_match>
"""

import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chicken import run
from chicken.model import MusicGen
from scripts.s_match import heard, played

MODELS, KINDS, FOLDS = ("untrained", "musicgen-medium", "musicgen-large", "audiogen", "stableaudio"), ("spoken", "aloud"), 5


def untrained():
    """The residual streams of s_match's voices in MusicGen-medium with its decoder's weights drawn at random."""
    model = MusicGen("facebook/musicgen-medium")
    torch.manual_seed(0)
    model.decoder = type(model.decoder)(model.decoder.config).eval().half().cuda()
    model.layers = model.decoder.model.decoder.layers
    return {k: np.stack([model.holds(played(r, k)) for r, _ in found]) for k, found in heard()[0].items() if k.split("-")[0] in KINDS}


def main():
    d, src, rows, random = run.out(), run.of("s_match", sys.argv[1]), [], untrained()
    for m in MODELS:
        for k in KINDS:
            of = [f"{k}-{x}" for x in ("animals", "instruments")]
            voices = pd.concat([pd.read_parquet(f"{src}/{'musicgen-medium' if m == 'untrained' else m}/{x}/heard.parquet") for x in of], ignore_index=True)
            stream = np.concatenate([random[x] if m == "untrained" else np.load(f"{src}/{m}/{x}/stream.npy") for x in of])
            if len(stream) != len(voices):
                raise ValueError(f"{len(stream)} streams for {len(voices)} voices of {m}")
            voices["n"] = voices.groupby("thing").thing.transform("size")
            keep = np.flatnonzero(voices.n >= 20)  # names with enough speakers to split
            y, who = voices.thing.to_numpy()[keep], voices.origin.fillna(voices.id).to_numpy()[keep]  # a few clips of the corpus have no speaker
            for block in range(stream.shape[1]):
                x, right = stream[keep, block].astype(np.float32), np.zeros(len(keep), bool)
                for train, test in GroupKFold(FOLDS).split(x, y, who):
                    model = make_pipeline(StandardScaler(), RidgeClassifier(1e4, class_weight="balanced")).fit(x[train], y[train])
                    right[test] = model.predict(x[test]) == y[test]
                rows.append(dict(model=m, voice=k, block=block, right=right.mean(), chicken=right[y == "chicken"].mean(), guess=1 / len(set(y)), names=len(set(y)), clips=len(keep)))
            t = pd.DataFrame(rows).query("model == @m and voice == @k")
            print(m, k, f"{len(keep)} clips, {len(set(y))} names, a guess {1 / len(set(y)):.3f}, block 0 {t.right.iloc[0]:.3f}, best {t.right.max():.3f} at {int(t.block[t.right.idxmax()])}, last {t.right.iloc[-1]:.3f}", flush=True)
    pd.DataFrame(rows).to_parquet(f"{d}/told.parquet")


if __name__ == "__main__":
    main()
