"""The words of the analysis in which the model shows its own neighbours. No one chose them: a rule did."""

import random

import nltk
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordfreq import top_n_list

NOUNS, PSEUDO = 5000, 500
# Asked for as tags, titles and descriptions, since the model's own captions were mixed from these. The first is the question's own.
TEMPLATES = ("{} music", "music for {}", "genre: {}", "a {} song", "{} theme", "{}")
HALVES = ([0, 1, 2], [3, 4, 5])  # found on the first, looked for again on the second


def nouns():
    """The NOUNS most frequent English words that are nouns first: in WordNet, in their base form, and used as a noun in its
    tagged texts at least as often as any other part of speech."""
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet
    count = lambda w, pos: sum(x.count() for x in wordnet.lemmas(w, pos))
    out = []
    for w in top_n_list("en", 60000):
        if (len(w) > 2 and w.isascii() and w.isalpha() and w not in ENGLISH_STOP_WORDS and wordnet.morphy(w, "n") == w
                and count(w, "n") >= sum(count(w, p) for p in "var")):
            out.append(w)
            if len(out) == NOUNS:
                return out
    raise RuntimeError(f"only {len(out)} nouns by the rule")


def kind(word):
    """WordNet's file for the noun's commonest sense: animal, food, artifact, act... None for a word it has no noun for."""
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet
    senses = [x for x in wordnet.lemmas(word, "n")]
    return max(senses, key=lambda x: x.count()).synset().lexname().removeprefix("noun.") if senses else None


def pseudowords(words):
    """PSEUDO strings that look like `words` and are not words: letters drawn by the two before them."""
    rng, real, nexts = random.Random(0), set(top_n_list("en", 300000)), {}
    for w in words:
        w = f"^^{w}$"
        for i in range(len(w) - 2):
            nexts.setdefault(w[i : i + 2], []).append(w[i + 2])
    out = set()
    while len(out) < PSEUDO:
        w = "^^"
        while w[-1] != "$":
            w += rng.choice(nexts[w[-2:]])
        if 4 <= len(w) - 3 <= 9 and w[2:-1] not in real:
            out.add(w[2:-1])
    return sorted(out)
