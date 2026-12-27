"""Does a model that has heard no voices, or no named sounds, know a name for what it hears: a recorded animal, an instrument, or a person saying its name?

Every recording is scored under every name of its kind, in each of TEMPLATES, by how well the model predicts it with that prompt. If a name goes with its own recordings, they are
the easiest for it. Four kinds of recording: the animals and instruments of s_hear, and people (the Multilingual Spoken Words Corpus) and a synthetic voice (Piper) saying the
animals' and the instruments' names.

Kept in ~/out/s_match/<run>/<model>/<kind>/: heard.parquet, a row per recording; fits.npy (recording, name, template), the last name being no text; stream.npy, the residual stream
after each block with no text. ~/out/s_match/<run>/said.parquet has what a transcriber makes of each voice, before and after MusicGen's codec.

python -m scripts.s_match <musicgen-large, musicgen-medium, audiogen or stableaudio> ...
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from chicken import match, recordings, run
from chicken.model import MusicGen
from chicken.voices import Transcriber, aloud, spoken
from scripts.s_hear import SETS

TEMPLATES = ("{w}", "the sound of {a}", 'a person saying "{w}"')
EACH, SPEAKERS = 60, 40
SECONDS = dict(animals=5, instruments=5, spoken=1, aloud=1.5)


def load(name):
    if name == "audiogen":
        from chicken.audiogen import AudioGen
        return AudioGen()
    if name == "stableaudio":
        from chicken.second import StableAudio
        return StableAudio()
    return MusicGen(f"facebook/{name}")


def prompts(names):
    return [t.format(w=w, a=("an " if w[0] in "aeiou" else "a ") + w) for w in names for t in TEMPLATES]


def heard():
    """Recordings by kind, each with the thing it is of or names, and the names of each kind."""
    names = {k: sorted(set(s.audioset.values())) for k, s in SETS.items()}
    kinds = {}
    for k, s in SETS.items():
        found, of = s.found()
        kinds[k] = [(r, of[r.label]) for r in found if of[r.label] in names[k]]
    every = [w for ws in names.values() for w in ws]
    for k, found in dict(spoken=spoken(every, EACH), aloud=aloud(every, SPEAKERS)).items():
        for of in SETS:
            kinds[f"{k}-{of}"] = [(r, r.label) for r in found if r.label in names[of]]
    return kinds, names


def played(recording, kind):
    """A recording as the models are given it: its loudest part, at one loudness."""
    a = recordings.loudest(recording.audio, SECONDS[kind.split("-")[0]])
    a = a * (0.1 / recordings.level(a))
    return (a / max(1.0, np.abs(a).max())).astype(np.float32)


def main():
    d, (kinds, names) = run.out(), heard()
    calls = {}
    for k, found in kinds.items():
        calls[k] = [played(r, k) for r, _ in found]
        print(k, len(found), pd.Series([t for _, t in found]).value_counts().to_dict(), flush=True)
    json.dump(dict(templates=TEMPLATES, names=names), open(f"{d}/given.json", "w"))
    for name in sys.argv[1:]:
        model = load(name)
        for k, found in kinds.items():
            of = names[k.split("-")[-1]]
            os.makedirs(f"{d}/{name}/{k}", exist_ok=True)
            length = SECONDS[k.split("-")[0]]
            audio = calls[k] if name != "stableaudio" else [recordings.alone(a, max(2, int(length))) for a in calls[k]]
            asked = model.asked(prompts(of), len(audio[0]) / recordings.RATE)
            fits = np.stack([model.fits(a, asked) for a in audio])
            thing = [t for _, t in found]
            pd.DataFrame([dict(source=r.source, id=r.id, origin=r.origin, thing=t, seconds=len(a) / recordings.RATE) for (r, t), a in zip(found, calls[k])]).assign(none=fits[:, -1]).to_parquet(f"{d}/{name}/{k}/heard.parquet")
            fits = fits[:, :-1].reshape(len(fits), len(of), len(TEMPLATES))
            np.save(f"{d}/{name}/{k}/fits.npy", fits.astype(np.float32))
            np.save(f"{d}/{name}/{k}/stream.npy", np.stack([model.holds(a) for a in audio]))
            for t, template in enumerate((*TEMPLATES, "mean")):
                m = match.table(fits[..., t] if t < len(TEMPLATES) else fits.mean(-1), thing, of)
                print(name, k, template, match.own(m).round(3).to_dict(), {w: round(float(m[of.index(w), of.index(w)]), 2) for w in of if w in ("chicken", "duck", "piano", "guitar")}, flush=True)
        if name == "musicgen-large":
            voices = [k for k in kinds if k not in SETS]
            after = {k: [model.decode(model.encode(torch.as_tensor(a)[None]))[0].cpu().numpy() for a in calls[k]] for k in voices}
        del model
        torch.cuda.empty_cache()
        if name == "musicgen-large":
            hears, rows = Transcriber(), []
            for k in voices:
                for (r, t), x, y in zip(kinds[k], hears(calls[k]), hears(after[k])):
                    rows.append(dict(kind=k, id=r.id, thing=t, before=x, after=y))
            said = pd.DataFrame(rows)
            said.to_parquet(f"{d}/said.parquet")
            right = lambda c: [t in x.lower() for t, x in zip(said.thing, said[c])]
            print(said.assign(before=right("before"), after=right("after")).groupby("kind")[["before", "after"]].mean().round(3).to_string(), flush=True)
            del hears
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
