"""How well a name goes with its own recordings, from a score of every recording under every name."""

import numpy as np
import pandas as pd

SHUFFLES = 20000


def auc(score, positive):
    """Of each column of `score`, over the rows: the chance that a positive row is above another."""
    ranks = score.argsort(0).argsort(0).float() + 1
    n = positive.sum()
    return (ranks[positive].sum(0) - n * (n + 1) / 2) / (n * (len(positive) - n))


def table(fits, thing, names):
    """AUC of name i on the recordings of thing j against the rest, from `fits` (recording, name). A recording's fits are standardised over the names first, since one is easier to
    predict than another whatever it is called."""
    import torch
    z = torch.as_tensor((fits - fits.mean(1, keepdims=True)) / fits.std(1, keepdims=True))
    return torch.stack([auc(z, torch.as_tensor(np.asarray(thing) == n)) for n in names], 1).numpy()


def own(m):
    """The mean AUC of a name on its own recordings, what a shuffle of the names gives (95% of them), and how often one does as well."""
    rng = np.random.default_rng(0)
    chance = np.array([m[np.arange(len(m)), rng.permutation(len(m))].mean() for _ in range(SHUFFLES)])
    return pd.Series(dict(own=np.diag(m).mean(), low=np.quantile(chance, 0.025), high=np.quantile(chance, 0.975), p=(chance >= np.diag(m).mean()).mean()))
