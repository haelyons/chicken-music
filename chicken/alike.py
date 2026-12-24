"""How alike two words' music sounds, from what the listeners made of the clips of s_nouns."""

import numpy as np
import pandas as pd


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def alike(clips, ast, panns, clap, word="chicken"):
    """Every word's likeness to `word`: the mean of two cosines, of the taggers' log odds and of CLAP's vectors. A word is the mean of its clips, each
    dimension standardised over the words."""
    wide = clips[clips.group == "wide"]
    words = list(dict.fromkeys(wide.word))

    def unit(x):
        m = x[wide.index].reshape(len(words), len(wide) // len(words), x.shape[1]).mean(1)
        m = (m - m.mean(0)) / m.std(0)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    at = words.index(word)
    like = np.mean([r @ r[at] for r in map(unit, ((logit(ast) + logit(panns)) / 2, clap))], 0)
    return pd.Series(like, words).drop(word).sort_values(ascending=False)
