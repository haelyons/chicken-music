"""Does MusicGen-large hear that a chicken is a chicken, and by which block?

A ridge classifier on the residual stream after each block, no text, learns chickens from the other animals on AudioSet (s_hear) and is
tried on ESC-50 and FSD50K. Beside it: the same on measures of the signal alone, and what the taggers, which were taught the class, make of the
same audio after the codec. The same for each animal of the second source.

Kept in ~/out/s_probe/<run>/probe.parquet: a row per animal and block, with the AUC on the second source; block -1 is the signal's.

python -m scripts.s_probe <run of s_hear>
"""

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chicken import run

SIGNAL = ["onsets_per_s", "gap_spread", "tempo", "percussive", "centroid", "below_100hz", "quiet"]


def main():
    d, hear = run.out(), run.of("s_hear", sys.argv[1])
    heard, S = pd.read_parquet(f"{hear}/heard.parquet"), np.load(f"{hear}/stream.npy", mmap_mode="r")
    first, second = np.flatnonzero(heard.source == "audioset"), np.flatnonzero(heard.source.isin(["esc50", "fsd50k"]))
    rows = []
    for layer in range(-1, S.shape[1]):
        x = heard[SIGNAL].fillna(heard[SIGNAL].median()).to_numpy() if layer < 0 else S[:, layer].astype(np.float32)
        for animal in sorted(heard.animal.iloc[second].unique()):
            y = (heard.animal == animal).to_numpy()
            model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(1, 6, 11), class_weight="balanced")).fit(x[first], y[first])
            rows.append(dict(animal=animal, layer=layer, auc=roc_auc_score(y[second], model.decision_function(x[second]))))
        print(layer, flush=True)
    y = (heard.animal == "chicken").to_numpy()[second]
    print({t: roc_auc_score(y, heard[t].iloc[second]) for t in ("ast", "panns")}, flush=True)
    pd.DataFrame(rows).to_parquet(f"{d}/probe.parquet")


if __name__ == "__main__":
    main()
