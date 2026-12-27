"""Can a model that does not know what a spoken name means at least tell one from another?

A ridge classifier on the residual stream after each block, with no text, learns which of the names of s_match a voice says from some speakers and is tried on others, in FOLDS turns; people
and the synthetic voice apart. Block 0, one step from the codes themselves, stands for what the sound alone gives.

Kept in ~/out/s_tell/<run>/told.parquet: a row per model, kind of voice and block, with the share told right, and that of a guess.

python -m scripts.s_tell <run of s_match>
"""

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chicken import run

MODELS, KINDS, FOLDS = ("musicgen-medium", "musicgen-large", "audiogen", "stableaudio"), ("spoken", "aloud"), 5


def main():
    d, src, rows = run.out(), run.of("s_match", sys.argv[1]), []
    for m in MODELS:
        for k in KINDS:
            parts = [f"{src}/{m}/{k}-{of}" for of in ("animals", "instruments")]
            heard = pd.concat([pd.read_parquet(f"{p}/heard.parquet") for p in parts], ignore_index=True)
            stream = np.concatenate([np.load(f"{p}/stream.npy") for p in parts])
            heard["n"] = heard.groupby("thing").thing.transform("size")
            keep = np.flatnonzero(heard.n >= 20)  # names with enough speakers to split
            y, who = heard.thing.to_numpy()[keep], heard.origin.fillna(heard.id).to_numpy()[keep]  # a few clips of the corpus have no speaker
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
