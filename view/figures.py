"""The charts and tables of the pages, each from the runs that hold it. Nothing in them is typed in."""

import math

import numpy as np
import pandas as pd

from chicken.alike import alike, logit
from chicken.words import GROUPS
from view.page import COLOUR, GREY, both, player
from view.runs import RUNS, array, listing, table

TAGGERS = {"ast": "AST", "panns": "PANNs CNN14"}
CHICKEN = ("Chicken, rooster", "Cluck", "Crowing, cock-a-doodle-doo")
LEVELS = {"codec": "Alone, after the codec", "+10 dB": "10 dB louder than the music", "+0 dB": "As loud as the music", "-10 dB": "10 dB quieter", "-20 dB": "20 dB quieter"}
FALSE_ALARM = 0.01
SOUNDS = {"Bass guitar": "Guitare basse", "Plucked string instrument": "Instrument à cordes pincées", "Bowed string instrument": "Instrument à cordes frottées", "Double bass": "Contrebasse", "Cello": "Violoncelle", "Saxophone": "Saxophone",
          "Electronic tuner": "Accordeur électronique", "Musical instrument": "Instrument de musique", "Orchestra": "Orchestre", "Harmonica": "Harmonica", "Boing": "Boing", "Gargling": "Gargarisme", "Fireworks": "Feu d'artifice", "Scratch": "Grattement",
          "Scratching (performance technique)": "Scratch (technique de DJ)", "Rapping": "Rap", "Hip hop music": "Hip-hop", "Dubstep": "Dubstep"}  # the taggers' classes in French, those of the index's chart


def interval(k, n, z=1.96):
    """A share's 95% interval, by Wilson's method."""
    p, m = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return (p + z * z / (2 * n)) / m - half, (p + z * z / (2 * n)) / m + half


def heard():
    """The clips of s_generate with each tagger's highest chicken probability, and the threshold 1% of the captions' clips pass."""
    clips, labels = table("s_generate", "clips"), listing("s_listen", "labels")
    at = [labels.index(c) for c in CHICKEN]
    for t in TAGGERS:
        clips[t] = array("s_listen", t)[:, at].max(1)
    bar = {t: float(np.quantile(clips[t][clips.group == "caption"], 1 - FALSE_ALARM)) for t in TAGGERS}
    return clips, bar


def shares(rows, order, title, width=360):
    """A dot and its 95% interval to a row and tagger: a row is (name, tagger, passed, of)."""
    points = []
    for name, tagger, k, n in rows:
        low, high = interval(k, n)
        points.append(dict(name=name, tagger=tagger, share=k / n, low=low, high=high, count=f"{k} of {n}"))
    y = {"field": "name", "type": "nominal", "sort": order, "title": None}
    offset = {"field": "tagger", "type": "nominal", "sort": list(TAGGERS.values())}
    x = lambda f: {"field": f, "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": {"format": "%"}, "title": title}
    colour = {"field": "tagger", "type": "nominal", "title": "Tagger", "scale": {"domain": list(TAGGERS.values()), "range": ["#f58518", "#4c78a8"]}}
    tips = [{"field": "name", "title": "Clips"}, {"field": "tagger", "title": "Tagger"}, {"field": "count", "title": "Heard as a chicken"}]
    return dict(width=width, height={"step": 11}, data={"values": points}, layer=[
        {"mark": {"type": "rule", "opacity": 0.6}, "encoding": {"y": y, "yOffset": offset, "x": x("low"), "x2": {"field": "high"}, "color": colour}},
        {"mark": {"type": "point", "filled": True, "size": 45, "opacity": 1}, "encoding": {"y": y, "yOffset": offset, "x": x("share"), "color": colour, "tooltip": tips}}])


def birds():
    """How many clips each tagger hears a chicken in: real ones in music, by loudness, and the model's own."""
    clips, bar = heard()
    real = table("s_calibrate", "heard")
    real = real[real.label.isin(["hen", "rooster", "Chicken_and_rooster"])]
    rows = [(f"Real chicken: {name[0].lower()}{name[1:]}", TAGGERS[t], int((real[t][real.condition == c] > bar[t]).sum()), int((real.condition == c).sum()))
            for c, name in LEVELS.items() for t in TAGGERS]
    shown = ["chicken music", "chickens clucking", "a rooster crowing", "hen music", "the Chicken Dance music", "banjo chicken chase music", "duck music", "music"]
    for p in shown:
        mine = clips[(clips.prompt == p) & (clips.group != "caption")]
        rows += [(f"“{p}”", TAGGERS[t], int((mine[t] > bar[t]).sum()), len(mine)) for t in TAGGERS]
    return shares(rows, list(dict.fromkeys(r[0] for r in rows)), "Share of clips a tagger hears a chicken in"), rows


def tagged(script="s_generate", listen=None):
    """Clips and the mean of the two taggers' log odds of every AudioSet class."""
    run, part = listen or (None, "")
    clips, labels = table(script, "clips"), listing("s_listen", f"{part}labels", run)
    return clips, (logit(array("s_listen", f"{part}ast", run)) + logit(array("s_listen", f"{part}panns", run))) / 2, np.array(labels)


def wordings(word="chicken", top=12):
    """What sets a word's music apart from the other fifteen words' in every one of six wordings: the classes that move the same way in all."""
    clips, odds, labels = tagged("s_nouns", (RUNS["s_listen_nouns"], "s_nouns/"))
    deep = clips[clips.group == "deep"]
    words = list(dict.fromkeys(deep.word))
    x = np.stack([[odds[deep.index[(deep.word == w) & (deep.template == t)]].mean(0) for t in range(6)] for w in words])
    z = x[words.index(word)] - np.delete(x, words.index(word), 0).mean(0)
    mean, same = z.mean(0), (np.sign(z) == np.sign(z.mean(0))).all(0)
    order = [i for i in np.argsort(-mean) if same[i]]
    kept = [i for i in order if mean[i] > 0][:top] + [i for i in order if mean[i] < 0][-top // 2 :]
    name = {i: both(labels[i], SOUNDS[labels[i]]) for i in kept}
    points = [dict(label=name[i], wording=t, move=float(z[t, i])) for i in kept for t in range(6)]
    means = [dict(label=name[i], move=float(mean[i])) for i in kept]
    y = {"field": "label", "type": "nominal", "sort": list(name.values()), "title": None}
    x = {"field": "move", "type": "quantitative", "title": both("Change in the class's log odds", "Variation de la log-cote de la classe")}
    return dict(width=420, height={"step": 18}, layer=[
        {"data": {"values": [{"zero": 0}]}, "mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"x": {"field": "zero", "type": "quantitative"}}},
        {"data": {"values": points}, "mark": {"type": "point", "filled": True, "size": 22, "color": GREY, "opacity": 0.6}, "encoding": {"x": x, "y": y}},
        {"data": {"values": means}, "mark": {"type": "tick", "thickness": 3, "color": COLOUR["chicken"]}, "encoding": {"x": x, "y": y, "tooltip": [{"field": "label", "title": both("Sound", "Son")}, {"field": "move", "title": both("Change", "Variation"), "format": ".2f"}]}}])


def likenesses():
    """Every word's likeness to chicken by the sound of its music."""
    run = RUNS["s_listen_nouns"]
    return alike(table("s_nouns", "clips"), *(array("s_listen", f"s_nouns/{t}", run) for t in ("ast", "panns", "clap")))


def going():
    """What the model adds after three seconds of an animal or of music, by prompt."""
    went = table("s_continue", "went")
    music, rows = went[went.animal == "music"], []
    bar = {t: float(np.quantile(music[f"added {t} chicken"], 1 - FALSE_ALARM)) for t in TAGGERS}
    names = {"": "no text", "music": "“music”", "chicken music": "“chicken music”", "chickens clucking": "“chickens clucking”"}
    for animal in ("chicken", "crow", "dog", "cow", "music"):
        for prompt, name in names.items() if animal == "chicken" else [("", "no text")]:
            mine = went[(went.animal == animal) & (went.prompt == prompt)]
            label = f"After {'a ' if animal != 'music' else ''}{animal}, {name}"
            rows += [(label, TAGGERS[t], int((mine[f"added {t} chicken"] > bar[t]).sum()), len(mine)) for t in TAGGERS]
    return shares(rows, list(dict.fromkeys(r[0] for r in rows)), "Share of what it added that a tagger hears a chicken in"), rows


def met(run=None, last=47, top=0.68):
    """By block, how well a thing's word tells its own recordings from the others', for animals and for instruments, and what a shuffle of the names gives."""
    lines, bands, rng = [], [], np.random.default_rng(0)
    for name, thing in ((both("Animals", "Animaux"), "chicken"), ("Instruments", "guitar")):
        w = table("s_meet", f"{thing}/words", run)
        for layer, g in w.groupby("layer"):
            m = g.pivot(index="word", columns="sound", values="auc").to_numpy()
            chance = [m[np.arange(len(m)), rng.permutation(len(m))].mean() for _ in range(4000)]
            lines.append(dict(things=f"{name} ({len(m)})", layer=layer, auc=float(np.diag(m).mean())))
            bands.append(dict(things=f"{name} ({len(m)})", layer=layer, low=float(np.quantile(chance, 0.025)), high=float(np.quantile(chance, 0.975))))
    block = both("Block", "Bloc")
    x = {"field": "layer", "type": "quantitative", "title": block, "scale": {"domain": [0, last]}}
    y = lambda f: {"field": f, "type": "quantitative", "title": both("AUC of a word on its own thing's recordings", "AUC d'un mot sur ses propres enregistrements"), "scale": {"domain": [0.42, top]}}
    colour = {"field": "things", "type": "nominal", "title": None, "scale": {"range": [COLOUR["chicken"], COLOUR["duck"]]}}
    return dict(width=520, height=260, layer=[
        {"data": {"values": bands}, "mark": {"type": "area", "opacity": 0.18}, "encoding": {"x": x, "y": y("low"), "y2": {"field": "high"}, "color": colour}},
        {"data": {"values": lines}, "mark": {"type": "line", "point": True}, "encoding": {"x": x, "y": y("auc"), "color": colour, "tooltip": [{"field": "things", "title": both("Kind", "Genre")}, {"field": "layer", "title": block}, {"field": "auc", "title": "AUC", "format": ".3f"}]}}]), pd.DataFrame(lines), pd.DataFrame(bands)


def near(blocks=(4, 12, 20, 28, 36, 44), top=10):
    """Chicken's nearest nouns in T5 and after a few blocks."""
    n = table("s_neighbours", "near")
    n = n[(n.word == "chicken") & (n.stratum == "noun")].sort_values("rank")
    row = lambda q: ", ".join(q.near.head(top))
    return [[both("T5, before the decoder", "T5, avant le décodeur"), row(n[n.site == "t5"])]] + [[f"{both('Block', 'Bloc')} {b}", row(n[(n.site == "stream") & (n.layer == b)])] for b in blocks]


def kinds(top=20):
    """WordNet's kind of chicken's nearest nouns, block by block, and of nouns at large."""
    n, kind = table("s_neighbours", "near"), table("s_neighbours", "kinds").set_index("word").kind
    say = lambda k: {"animal": "animal", "food": "food or plant", "plant": "food or plant", "artifact": "object", "person": "person", "act": "activity"}.get(k, "other")
    order, colours = ["animal", "food or plant", "object", "person", "activity", "other"], ["#f58518", "#54a24b", "#4c78a8", "#b279a2", "#eeca3b", "#bab0ac"]
    q = n[(n.word == "chicken") & (n.stratum == "noun") & (n.site == "stream")].sort_values("rank").groupby("layer").head(top)
    rows = q.assign(kind=q.near.map(kind).map(say)).groupby(["layer", "kind"]).size().rename("n").reset_index()
    at_large = kind.map(say).value_counts(normalize=True)
    return dict(width=520, height=220, data={"values": rows.to_dict("records")}, mark={"type": "bar", "width": 9}, encoding={
        "x": {"field": "layer", "type": "quantitative", "title": "Block", "scale": {"domain": [-1, 48]}}, "y": {"field": "n", "type": "quantitative", "stack": "zero", "title": f"Of chicken's {top} nearest nouns"},
        "color": {"field": "kind", "type": "nominal", "title": "Kind of noun", "sort": order, "scale": {"domain": order, "range": colours}},
        "order": {"field": "kind", "sort": "ascending"}, "tooltip": [{"field": "layer", "title": "Block"}, {"field": "kind"}, {"field": "n", "title": "Nouns"}]}), at_large


def larder(share=0.75):
    """The longest stretch of blocks in which at least that share of chicken's nearest nouns are animals, food or plants: its first block and its last."""
    rows = pd.DataFrame(kinds()[0]["data"]["values"])
    enough = rows[rows.kind.isin(["animal", "food or plant"])].groupby("layer").n.sum() >= share * rows.groupby("layer").n.sum()
    stretch = max((g for _, g in enough.groupby((~enough).cumsum())), key=sum)
    return stretch.index[stretch].min(), stretch.index[stretch].max()


def shops():
    """How near each shop's word is to each genre's, in T5 and in three stretches of the decoder: the share of nouns that are further from the genre."""
    p = table("s_neighbours", "pairs")
    parts = {"T5": ("t5", range(1)), "Blocks 8–23": ("stream", range(8, 24)), "Blocks 24–39": ("stream", range(24, 40)), "Blocks 40–47": ("stream", range(40, 48))}
    rows = []
    for part, (site, layers) in parts.items():
        q = p[(p.site == site) & p.layer.isin(layers) & p.a.isin(GROUPS["genre"]) & p.b.isin(GROUPS["shop"])].groupby(["a", "b"]).share.mean()
        rows += [dict(part=part, genre=a, shop=b, share=float(v)) for (a, b), v in q.items()]
    base = {"y": {"field": "shop", "type": "nominal", "sort": list(GROUPS["shop"]), "title": None}, "x": {"field": "genre", "type": "nominal", "sort": list(GROUPS["genre"]), "title": None}}
    return dict(data={"values": rows}, facet={"field": "part", "type": "nominal", "sort": list(parts), "title": None}, columns=2, spec={"width": 230, "height": 110, "layer": [
        {"mark": "rect", "encoding": {**base, "color": {"field": "share", "type": "quantitative", "title": "Nouns further off", "scale": {"scheme": "oranges", "domain": [0, 1]}, "legend": {"format": "%"}}}},
        {"mark": {"type": "text", "fontSize": 11, "color": "#1d1d1f"}, "encoding": {**base, "text": {"field": "share", "type": "quantitative", "format": ".0%"}}}]}), pd.DataFrame(rows)


def heard_by_block():
    """How well the residual stream tells recorded chickens from other animals, by block, and what the signal alone and the taggers do."""
    q = table("s_probe", "probe")
    q = q[q.thing == "chicken"].sort_values("layer")
    real = table("s_hear", "animals/heard")
    real = real[real.source.isin(["esc50", "fsd50k"])]
    from sklearn.metrics import roc_auc_score
    marks = {"Signal alone": float(q.auc[q.layer == -1].iloc[0]), **{name: float(roc_auc_score(real.thing == "chicken", real[t])) for t, name in TAGGERS.items()}}
    x, y = {"field": "layer", "type": "quantitative", "title": "Block", "scale": {"domain": [0, 47]}}, {"field": "auc", "type": "quantitative", "title": "AUC, chickens against other animals", "scale": {"domain": [0.65, 1]}}
    return dict(width=520, height=200, layer=[
        {"data": {"values": q[q.layer >= 0][["layer", "auc"]].to_dict("records")}, "mark": {"type": "line", "point": {"color": COLOUR["chicken"]}, "color": COLOUR["chicken"]}, "encoding": {"x": x, "y": y, "tooltip": [{"field": "layer", "title": "Block"}, {"field": "auc", "format": ".2f"}]}},
        {"data": {"values": [dict(name=k, auc=v) for k, v in marks.items()]}, "layer": [
            {"mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"y": y}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "x": 520, "fontSize": 11, "color": GREY}, "encoding": {"y": y, "text": {"field": "name"}}}]}]), q, marks


def pushed():
    """What each direction, added to "music", makes the taggers hear: the share of clips past the bar 1% of captioned music passes, for four classes of sound."""
    clips, labels = table("s_steer", "clips"), listing("s_listen", "s_steer/labels", RUNS["s_listen_steer"])
    captions = np.flatnonzero(table("s_generate", "clips").group == "caption")
    sounds = {"Chicken": CHICKEN, "Crow": ("Crow", "Caw"), "Alarm clock or beep": ("Alarm clock", "Beep, bleep"), "Music": ("Music",)}
    names = {("word", "chicken"): "The word chicken", ("word", "duck"): "The word duck", ("sound", "chicken"): "Recorded chicken, less other animals", ("sound", "crow"): "Recorded crow, less other animals",
             ("heard", "chicken"): "Recorded chicken, less music", ("heard", "dog"): "Recorded dog, less music", ("random", ""): "Random direction"}
    got, base = ({t: a(t) for t in TAGGERS} for a in (lambda t: array("s_listen", f"s_steer/{t}", RUNS["s_listen_steer"]), lambda t: array("s_listen", t)[captions]))
    rows = []
    for sound, classes in sounds.items():
        at = [labels.index(c) for c in classes]
        if sound == "Music":
            passed = np.mean([got[t][:, at].max(1) for t in TAGGERS], 0)
        else:
            passed = np.all([got[t][:, at].max(1) > np.quantile(base[t][:, at].max(1), 1 - FALSE_ALARM) for t in TAGGERS], 0)
        for (kind, word, layer, strength), i in clips.groupby(["group", "word", "layer", "strength"]).groups.items():
            rows.append(dict(direction=names[kind, word], block=f"Block {layer}", strength=str(strength), sound=sound if sound != "Music" else "Music (mean probability)", share=float(passed[clips.index.get_indexer(i)].mean())))
    x = {"field": "strength", "type": "nominal", "title": "Strength", "axis": {"labelAngle": 0}}
    y = {"field": "direction", "type": "nominal", "sort": list(names.values()), "title": None}
    return dict(data={"values": rows}, facet={"row": {"field": "sound", "type": "nominal", "title": None, "sort": [*list(sounds)[:-1], "Music (mean probability)"]}, "column": {"field": "block", "type": "nominal", "title": None}},
                spec={"width": 120, "height": 120, "mark": "rect", "encoding": {"x": x, "y": y, "color": {"field": "share", "type": "quantitative", "title": "Share of clips", "scale": {"scheme": "oranges", "domain": [0, 1]}, "legend": {"format": "%"}},
                      "tooltip": [{"field": "direction"}, {"field": "strength"}, {"field": "sound"}, {"field": "share", "format": ".0%"}]}}), pd.DataFrame(rows)


def clip(part, **about):
    """The players of the clips of s_clips in a part that match."""
    c = table("s_clips", "clips")
    c = c[c.part == part]
    for k, v in about.items():
        c = c[c[k] == v]
    if c.empty:
        raise ValueError(f"no clip of {part} with {about}")
    return " ".join(player(f"audio/{f}") for f in c.sort_values("seed").file)


def entered(run, listen):
    """How far a clip goes from one prompt's music to the other's when only some blocks read the other, and when all but those do. The way between the two prompts is
    found on half the seeds and measured on the other half, by the taggers' log odds and by CLAP, and the two are averaged."""
    clips = table("s_enter", "clips", run)
    heard = {t: array("s_listen", f"s_enter/{t}", listen) for t in ("ast", "panns", "clap")}
    spaces = [x for x in ((logit(heard["ast"]) + logit(heard["panns"])) / 2, heard["clap"])]
    halves = [(np.arange(0, 32), np.arange(32, 64)), (np.arange(32, 64), np.arange(0, 32))]
    rows, rng = [], np.random.default_rng(0)
    for pair, g in clips.groupby("group", sort=False):
        at = {k: q.index.to_numpy() for k, q in g.groupby(["word", "layer"])}
        for (kind, layer), index in at.items():
            if layer < 0:
                continue

            def moved(seeds):
                out = []
                for x in spaces:
                    x = (x - x.mean(0)) / x.std(0)
                    none, whole, some = x[at["only", -1]], x[at["but", -1]], x[index]
                    for find, test in seeds:
                        way = whole[find].mean(0) - none[find].mean(0)
                        out.append((some[test].mean(0) - none[test].mean(0)) @ way / ((whole[test].mean(0) - none[test].mean(0)) @ way))
                return float(np.mean(out))
            draws = [moved([(rng.choice(a, 32), rng.choice(b, 32)) for a, b in halves]) for _ in range(100)]
            rows.append(dict(pair=pair, kind=kind, layer=int(layer), share=moved(halves), low=float(np.quantile(draws, 0.025)), high=float(np.quantile(draws, 0.975))))
    return pd.DataFrame(rows)


def entering(rows, width, names):
    """entered() as bars, a panel to a pair."""
    rows = rows[rows.kind == "only"].assign(pair=lambda t: t.pair.map(names), blocks=lambda t: [f"{a}–{a + width - 1}" if width > 1 else str(a) for a in t.layer])
    order = list(dict.fromkeys(rows.blocks))
    x = {"field": "blocks", "type": "nominal", "sort": order, "title": "Blocks that read the second prompt", "axis": {"labelAngle": 0 if width == 1 else -45}}
    y = lambda f: {"field": f, "type": "quantitative", "title": "Share of the way to its music", "axis": {"format": "%"}}
    return dict(data={"values": rows.to_dict("records")}, facet={"field": "pair", "type": "nominal", "title": None, "sort": list(names.values())}, columns=2, spec={"width": 260, "height": 200, "layer": [
        {"mark": {"type": "bar", "color": COLOUR["chicken"]}, "encoding": {"x": x, "y": y("share"), "tooltip": [{"field": "blocks"}, {"field": "share", "format": ".0%"}]}},
        {"mark": {"type": "rule", "color": GREY}, "encoding": {"x": x, "y": y("low"), "y2": {"field": "high"}}}]})


def cored(second=False, up=9, down=4):
    """What -core, -core with a hyphen and -wave add to chicken's music and take away: the music classes chickencore moves most, for each suffix."""
    run = RUNS["s_core_second" if second else "s_core"]
    clips, labels = table("s_core", "stableaudio/clips" if second else "clips", run), np.array(listing("s_listen", "s_core/labels", run))
    odds = (logit(array("s_listen", "s_core/ast", run)) + logit(array("s_listen", "s_core/panns", run))) / 2
    mean = lambda word, suffix: odds[clips.index[(clips.word == word) & (clips["style"] == suffix)]].mean(0)
    music = np.arange(list(labels).index("Music") + 1, list(labels).index("Exciting music") + 1)
    names = {"core": "chickencore", "-core": "chicken-core", "wave": "chickenwave"}
    moves = {name: mean("chicken", s) - mean("chicken", "") for s, name in names.items()}
    order = music[np.argsort(-moves["chickencore"][music])]
    kept = list(dict.fromkeys([*order[:up], *(list(labels).index(c) for c in ("Techno", "Heavy metal", "Disco", *(("Reggae", "Funny music", "Hip hop music") if second else ()))), *order[-down:]]))
    kept.sort(key=lambda i: -moves["chickencore"][i])
    points = [dict(label=labels[i], move=float(m[i]), suffix=name) for name, m in moves.items() for i in kept]
    colour = {"field": "suffix", "type": "nominal", "title": None, "scale": {"domain": list(names.values()), "range": ["#f58518", "#eeca3b", "#4c78a8"]}}
    return dict(width=420, height={"step": 18}, layer=[
        {"data": {"values": [{"zero": 0}]}, "mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"x": {"field": "zero", "type": "quantitative"}}},
        {"data": {"values": points}, "mark": {"type": "point", "filled": True, "size": 55, "opacity": 0.9}, "encoding": {"x": {"field": "move", "type": "quantitative", "title": "Change in the class's log odds from “chicken music”"},
            "y": {"field": "label", "type": "nominal", "sort": [labels[i] for i in kept], "title": None}, "color": colour, "tooltip": [{"field": "suffix"}, {"field": "label"}, {"field": "move", "format": ".2f"}]}}])


def both_models():
    """The share of clips in which both taggers hear a chicken, by prompt, for MusicGen-large and Stable Audio 3."""
    made, bar = heard()
    second, labels = table("s_second", "made/clips"), listing("s_listen", "s_second/labels", RUNS["s_second"])
    at = [labels.index(c) for c in CHICKEN]
    for t in TAGGERS:
        second[t] = array("s_listen", f"s_second/{t}", RUNS["s_second"])[:, at].max(1)
    rows, shown = [], ("a rooster crowing", "chickens clucking", "banjo chicken chase music", "rooster music", "chicken music, UK drill beat", "funky chicken music", "chicken music, funk", "chicken shop music", "chicken music", "music")
    for name, clips in (("MusicGen-large", made[made.group != "caption"]), ("Stable Audio 3 Medium", second)):
        for p in shown:
            mine = clips[clips.prompt == p]
            k = int(np.all([mine[t] > bar[t] for t in TAGGERS], 0).sum())
            low, high = interval(k, len(mine))
            rows.append(dict(prompt=f"“{p}”", model=name, share=k / len(mine), low=low, high=high, count=both(f"{k} of {len(mine)}", f"{k} sur {len(mine)}")))
    y, offset = {"field": "prompt", "type": "nominal", "sort": [f"“{p}”" for p in shown], "title": None}, {"field": "model", "type": "nominal"}
    x = lambda f: {"field": f, "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": {"format": "%"}, "title": both("Share of clips both taggers hear a chicken in", "Part des extraits où les deux étiqueteurs entendent une poule")}
    colour = {"field": "model", "type": "nominal", "title": both("Model", "Modèle"), "scale": {"range": ["#f58518", "#54a24b"]}}
    return dict(width=360, height={"step": 11}, data={"values": rows}, layer=[
        {"mark": {"type": "rule", "opacity": 0.6}, "encoding": {"y": y, "yOffset": offset, "x": x("low"), "x2": {"field": "high"}, "color": colour}},
        {"mark": {"type": "point", "filled": True, "size": 45, "opacity": 1}, "encoding": {"y": y, "yOffset": offset, "x": x("share"), "color": colour, "tooltip": [{"field": "prompt", "title": "Prompt"}, {"field": "model", "title": both("Model", "Modèle")}, {"field": "count", "title": both("Clips", "Extraits")}]}}]), pd.DataFrame(rows)


def named(run=None):
    """Of each thing's recordings, the place its own word takes among all the words of its kind at picking them out, over every block."""
    out = {}
    for name, thing in (("animals", "chicken"), ("instruments", "guitar")):
        m = table("s_meet", f"{thing}/words", run).groupby(["word", "sound"]).auc.mean().unstack()
        out[name] = pd.Series({t: int((m[t] >= m.loc[t, t]).sum()) for t in m.columns})
    return out
