"""Can a voice carry a name from the text to a sound that the two were never heard together with?

MusicGen-medium, which learnt from music with the vocals taken out, is trained for STEPS steps on recordings of animals and of people saying their names. For the animals of a fold the
written name comes only with the spoken one, and the spoken one, under a text that names nothing, comes just before the animal's sound. The other animals get all three pairs. The arms
differ in the fold's animals alone:

- bridge: as above.
- crossed: the voice before each sound says the name of the next animal of the fold.
- silent: silence in place of the voice before the sound.
- named: as the other animals, the written name with the sound too.

Then, on recordings and speakers it was not trained on, does a name pick out its own (chicken/match.py), among the fold's animals and among the others: a written name the voices; a voice
the sounds that come after it; a written name the sounds, straight away; and a written name the sounds, by way of the model's own voice, which says the name first and is all that the
sound is predicted from. Sounds are also tried that it was trained on, with new speakers; for the fold's animals, no text named those either.

Kept in ~/out/s_teach/<run>/: learnt.parquet, a row per arm, fold, step, test, name and thing; said/, how each model says the names, and said.parquet, what a transcriber hears.

python -m scripts.s_teach <folds, as 012> <arm> ...
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile
import torch

from chicken import match, recordings, run
from chicken.model import FPS, RATE, MusicGen, Text
from chicken.voices import Transcriber, aloud, spoken
from scripts.s_hear import SETS

NAME, FOLDS, STEPS, BATCH, RATE_OF_LEARNING, WARM, DROP = "facebook/musicgen-medium", 3, 4000, 32, 5e-5, 100, 0.1
VOICE, SOUND = 50, 200  # frames
EACH, SPEAKERS, LEFT_OUT, TESTED, SOME, DRAWS = 60, 210, 10, 24, 8, 3
WITH_SOUND = ("the sound of {a}", "{a}", "a recording of {a}")
WITH_VOICE = ('a person saying "{w}"', "a person says {w}", "someone saying the word {w}")
WITH_BOTH = "a person speaking, then an animal"
SHARES = (0.3, 0.2, 0.5)  # of a batch: name and sound, name and voice, voice and sound
LOOK = (0, 1000, 2000, 3000)
VARIED, SPEEDS = 8, (0.85, 1.18)  # a recording to train on is taken this many times, each from a moment and at a speed of its own


def named(template, w):
    return template.format(w=w, a=("an " if w[0] in "aeiou" else "a ") + w)


def vary(rng, audio):
    """A recording from a random moment that is not silent, faster or slower."""
    n = SOUND // FPS * RATE
    faster, part = rng.uniform(*SPEEDS), np.zeros(1)
    while np.abs(part).max() < 0.1 * np.abs(audio).max():
        at = rng.integers(max(1, len(audio) - int(n * faster) + 1))
        part = audio[at : at + int(n * faster)]
    return np.interp(np.arange(0, len(part) - 1, faster), np.arange(len(part)), part).astype(np.float32)


class Heard:
    """Codes of the recordings of each animal and of its name, for training and for the test."""

    def __init__(self, model):
        found, of = SETS["animals"].found()
        self.names = sorted(set(of.values()))
        self.sounds, self.voices = {True: {w: [] for w in self.names}, False: {w: [] for w in self.names}}, {True: {w: [] for w in self.names}, False: {w: [] for w in self.names}}
        self.varied = {w: [] for w in self.names}
        rng = np.random.default_rng(0)

        def codes(audio, frames):
            a = recordings.loudest(audio, frames // FPS)
            a = recordings.alone(a, VOICE // FPS) if frames == VOICE else a * (0.1 / recordings.level(a))  # every voice is as long, with silence round it
            return model.encode(torch.as_tensor((a / max(1.0, np.abs(a).max())).astype(np.float32))[None])[0, :, :frames].cpu()

        for i in rng.permutation(len(found)):
            r, w = found[i], of[found[i].label]
            train = r.source == "audioset" and rng.random() < 0.7
            if train:
                self.varied[w].append([codes(vary(rng, r.audio), SOUND) for _ in range(VARIED)])
            if train or len(self.sounds[False][w]) < TESTED:
                self.sounds[train][w].append(codes(r.audio, SOUND))
        for r in spoken(self.names, EACH):
            self.voices[bool(rng.random() < 0.8)][r.label].append(codes(r.audio, VOICE))
        synthetic = aloud(self.names, SPEAKERS)
        left_out = {r.origin for r in synthetic[:LEFT_OUT]}  # the same speakers say every name
        for r in synthetic:
            self.voices[r.origin not in left_out][r.label].append(codes(r.audio, VOICE))
        self.silence = model.encode(torch.zeros(1, RATE))[0, :, :VOICE].cpu()
        for k, x in dict(sounds=self.sounds, voices=self.voices).items():
            print(k, {w: (len(x[True][w]), len(x[False][w])) for w in self.names}, flush=True)


def batch(rng, heard, fold, arm):
    """Texts, codes padded with zeros, and which frames there are."""
    texts, codes, crossed = [], [], dict(zip(fold, fold[1:] + fold[:1]))
    pick = lambda xs: xs[rng.integers(len(xs))]
    for kind in rng.choice(3, BATCH, p=SHARES):
        w = pick([w for w in heard.names if w not in fold or arm == "named"] if kind == 0 else heard.names)
        if kind == 1:
            texts.append(named(pick(WITH_VOICE), w))
            codes.append(pick(heard.voices[True][w]))
        else:
            sound = pick(pick(heard.varied[w]))
            if kind == 0:
                texts.append(named(pick(WITH_SOUND), w))
                codes.append(sound)
            else:
                texts.append(WITH_BOTH)
                voice = heard.silence if w in fold and arm == "silent" else pick(heard.voices[True][crossed[w] if w in fold and arm == "crossed" else w])
                codes.append(torch.cat([voice, sound], 1))
    n = max(c.shape[1] for c in codes)
    real = torch.zeros(BATCH, n)
    whole = torch.zeros(BATCH, codes[0].shape[0], n, dtype=torch.long)
    for i, c in enumerate(codes):
        whole[i, :, : c.shape[1]], real[i, : c.shape[1]] = c, 1
    texts = [t if rng.random() >= DROP else "" for t in texts]
    return texts, whole.cuda(), real.cuda()


def text(model, prompts):
    """As model.text, in tensors that training can use; an empty prompt is no text."""
    t = model.text(prompts)
    states, mask = t.states.clone(), t.mask.clone()
    for i, p in enumerate(prompts):
        if not p:
            states[i], mask[i] = 0, 0
    return Text(states, mask)


@torch.inference_mode()
def test(model, heard, fold, most, seed=0):
    """Rows of what names pick out, each among its own group of animals."""
    rng, rows = np.random.default_rng(seed), []
    asks = {t: text(model, [named(t, w) for w in heard.names]) for t in (WITH_SOUND[0], WITH_VOICE[0])}
    n, both = len(heard.names), text(model, [WITH_BOTH] * len(heard.names))
    first = lambda xs: xs[:most]
    own = {}
    for s in range(DRAWS):  # the model's own voices
        for w, c in zip(heard.names, model.generate(Text(asks[WITH_VOICE[0]].states, asks[WITH_VOICE[0]].mask), seed + s, VOICE).cpu()):
            own.setdefault(w, []).append(c)

    def after(voices, sound):
        """How well each name's voice predicts the sound that comes after it."""
        out = []
        for s in range(DRAWS):
            v = torch.stack([voices[w][s] for w in heard.names])
            x = torch.cat([v, sound[None].expand(n, -1, -1)], 2).cuda()
            out.append(model.likely(x, both)[:, VOICE:].mean(1))
        return torch.stack(out).mean(0)

    real = {w: [heard.voices[False][w][i] for i in rng.permutation(len(heard.voices[False][w]))[:DRAWS]] for w in heard.names}
    fits, thing = {}, {}

    def note(name, w, x):
        fits.setdefault(name, []).append(x)
        thing.setdefault(name, []).append(w)

    for w in heard.names:
        for c in first(heard.voices[False][w]):
            note("name and voice", w, model.likely(c[None].expand(n, -1, -1).cuda(), asks[WITH_VOICE[0]]).mean(1))
        for known, which in ((False, ""), (True, ", trained on")):
            for c in first(heard.sounds[known][w]):
                note(f"name and sound{which}", w, model.likely(c[None].expand(n, -1, -1).cuda(), asks[WITH_SOUND[0]]).mean(1))
                note(f"voice and sound{which}", w, after(real, c))
                note(f"name, aloud, and sound{which}", w, after(own, c))
    for k, x in fits.items():
        x, of = torch.stack(x).float().cpu().numpy(), np.array(thing[k])
        for group, ws in (("fold", fold), ("others", [w for w in heard.names if w not in fold])):
            at, mine = [heard.names.index(w) for w in ws], np.isin(of, ws)
            m = match.table(x[mine][:, at], of[mine], ws)
            rows += [dict(test=k, group=group, name=a, thing=b, auc=float(m[i, j])) for i, a in enumerate(ws) for j, b in enumerate(ws)]
    return rows, own


def main():
    d = run.out()
    model = MusicGen(NAME)
    heard = Heard(model)
    order = list(np.random.default_rng(0).permutation(heard.names))
    folds = [[str(w) for w in order[i::FOLDS]] for i in range(FOLDS)]
    json.dump(dict(folds=folds), open(f"{d}/given.json", "w"))
    model.decoder.float()
    start = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    rows, said = [], []

    def note(arm, i, step, most):
        model.decoder.eval()
        with torch.autocast("cuda", torch.bfloat16):
            got, own = test(model, heard, folds[i], most)
        rows.extend(dict(arm=arm, fold=i, step=step, **r) for r in got)
        t = pd.DataFrame(got)
        print(arm, i, step, t[t.name == t.thing].groupby(["test", "group"]).auc.mean().round(3).to_dict(), flush=True)
        pd.DataFrame(rows).to_parquet(f"{d}/learnt.parquet")
        return own

    for arm in sys.argv[2:]:
        for i, fold in ((int(i), folds[int(i)]) for i in sys.argv[1]):
            model.decoder.load_state_dict(start)
            rng, began = np.random.default_rng(i), time.time()
            learns = torch.optim.AdamW(model.decoder.parameters(), RATE_OF_LEARNING, weight_decay=0.01, fused=True)
            for step in range(STEPS):
                if step in LOOK:
                    note(arm, i, step, SOME)
                model.decoder.train()
                for g in learns.param_groups:
                    g["lr"] = RATE_OF_LEARNING * min(1, (step + 1) / WARM)
                texts, codes, real = batch(rng, heard, fold, arm)
                given = text(model, texts)
                with torch.autocast("cuda", torch.bfloat16):
                    loss = -(model.likely(codes, given) * real).sum() / real.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
                learns.step()
                learns.zero_grad(set_to_none=True)
                if step % 250 == 0:
                    print(arm, i, step, f"loss {loss.item():.3f}, {time.time() - began:.0f} s", flush=True)
            own = note(arm, i, STEPS, TESTED)
            audio = {w: [model.decode(c[None].cuda())[0].float().cpu().numpy() for c in cs] for w, cs in own.items()}
            hears = Transcriber()
            said += [dict(arm=arm, fold=i, name=w, draw=s, said=t) for w in heard.names for s, t in enumerate(hears(audio[w]))]
            pd.DataFrame(said).to_parquet(f"{d}/said.parquet")
            print(arm, i, "said", [(x["name"], x["said"]) for x in said[-DRAWS * len(heard.names) :]], flush=True)
            del hears
            os.makedirs(f"{d}/said", exist_ok=True)
            for w, xs in audio.items():
                for s, a in enumerate(xs):
                    soundfile.write(f"{d}/said/{arm}-{i}-{w}-{s}.ogg", a / max(1.0, np.abs(a).max()), RATE)
            del learns
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
