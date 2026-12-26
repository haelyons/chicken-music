"""neurons.html: the neurons nearest to chicken by word and by sound, what each answers to, and what blind readers made of them."""

import pandas as pd

from view.page import Page, both
from view.runs import table

FOUND = {"word": both("Neurons nearest to the word", "Neurones les plus proches du mot"), "sound": both("Neurons nearest to the recordings", "Neurones les plus proches des enregistrements"),
         "random": both("Neurons drawn at random", "Neurones tirés au hasard")}


def scores():
    """Each group's readings: how often a reading picks the higher of two held-out items, its own neuron's and another's."""
    reads = table("s_read", "reads")
    return reads, reads.groupby("by")[["words", "other_words", "clips", "other_clips"]].mean().loc[list(FOUND)]


def neurons_page(out):
    units, words, clips = (table("s_neurons", n) for n in ("neurons", "words", "clips"))
    reads, _ = scores()
    p = Page(both("Neurons nearest to chicken in MusicGen-large", "Neurones les plus proches de « chicken » dans MusicGen-large"), 3)
    p.nav()
    p.para("Each row is one MLP neuron. The first list is the nouns it answers to most, at the end of its range where chicken lies. The second is the "
           "recordings and the clips of music it answers to most, played with no text. The labels are two blind readings by Claude Sonnet 5.6 of the neuron's whole range.")
    p.contents()
    words = words[words.stratum == "noun"].assign(x=lambda t: t.filter(regex=r"^t\d").mean(axis=1))
    for by, name in FOUND.items():
        p.h2(name, by)
        rows = []
        for k in units.index[units.by == by]:
            u = units.loc[k]
            w = words[words.unit == k].sort_values("x", ascending=u.end == "low")
            c = clips[(clips.unit == k) & ((clips.source != "s_generate") | (clips.group == "caption"))].sort_values("activation", ascending=False)
            animals = c[c.source != "s_generate"].groupby("thing").activation.mean().sort_values(ascending=False).index[:3]
            music = [t[:110].rstrip() + "…" for t in c[c.source == "s_generate"].prompt.head(2)]
            rows.append([f"{u.layer}.{u.neuron}", ", ".join(w.word.head(12)), f"Recordings: {', '.join(animals)}. Music: {' / '.join(music)}", " / ".join(reads.label[reads.unit == k])])
        p.table(["Block.neuron", "Nouns", "Recordings and music", "Blind labels"], rows)
    p.write(out)
