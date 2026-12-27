"""voices.html: whether models that make music and sounds know a name for what they hear, whether they can say it, and whether a voice can carry a name to a sound."""

import numpy as np
import pandas as pd

from chicken import match
from view import figures as f
from view.page import COLOUR, GREY, Page, both, player
from view.runs import RUNS, array, listing, table

MODELS = {"musicgen-medium": "MusicGen-medium", "musicgen-large": "MusicGen-large", "audiogen": "AudioGen-medium", "stableaudio": "Stable Audio 3 Medium"}
PAINT = {"scale": {"domain": list(MODELS.values()), "range": ["#f58518", "#e45756", "#4c78a8", "#54a24b"]}}
KINDS = {"animals": both("Animals' sounds", "Bruits d'animaux"), "instruments": both("Instruments' sounds", "Sons d'instruments"), "spoken-animals": both("People saying animals' names", "Des gens disant des noms d'animaux"),
         "aloud-animals": both("A synthetic voice saying animals' names", "Une voix de synthèse disant ces noms"), "spoken-instruments": both("People saying instruments' names", "Des gens disant des noms d'instruments"),
         "aloud-instruments": both("A synthetic voice saying instruments' names", "Une voix de synthèse disant ces noms ")}  # a chart has one row to a name, so the last differs from the fourth by a space
ASK = {"animals": 1, "instruments": 1}  # the template a kind is asked for in: "the sound of a ...", and for voices "a person saying ..."
ROUTES = {"name and sound": "The name alone", "name, aloud, and sound": "The model says the name first"}
ARMS = {"bridge": "Its own name", "crossed": "Another animal's name", "silent": "Silence", "named": "Its own name, and the written name with the sound too"}


def matched():
    """The mean AUC of a name on its own recordings, by model and kind of recording, and what shuffled names give."""
    names, rows = listing("s_match", "given")["names"], []
    for m, model in MODELS.items():
        for k, kind in KINDS.items():
            heard, fits, of = table("s_match", f"{m}/{k}/heard"), array("s_match", f"{m}/{k}/fits"), names[k.split("-")[-1]]
            got = match.own(match.table(fits[..., ASK.get(k, 2)], heard.thing, of))
            rows.append(dict(model=model, kind=kind, of=len(of), n=len(heard), **got))
    return pd.DataFrame(rows)


def matched_chart(t):
    y, offset = {"field": "kind", "type": "nominal", "sort": list(KINDS.values()), "title": None}, {"field": "model", "type": "nominal", "sort": list(MODELS.values())}
    x = lambda c: {"field": c, "type": "quantitative", "title": both("AUC of a name on its own recordings", "AUC d'un nom sur ses propres enregistrements"), "scale": {"domain": [0.35, 1]}}
    colour = {"field": "model", "type": "nominal", "title": both("Model", "Modèle"), "sort": list(MODELS.values()), **PAINT}
    return dict(width=420, height={"step": 13}, data={"values": t.to_dict("records")}, layer=[
        {"mark": {"type": "rule", "strokeWidth": 7, "opacity": 0.35, "color": GREY}, "encoding": {"y": y, "yOffset": offset, "x": x("low"), "x2": {"field": "high"}}},
        {"mark": {"type": "point", "filled": True, "size": 60, "opacity": 1}, "encoding": {"y": y, "yOffset": offset, "x": x("own"), "color": colour, "tooltip": [
            {"field": "model", "title": both("Model", "Modèle")}, {"field": "kind", "title": both("Recordings", "Enregistrements")}, {"field": "own", "title": "AUC", "format": ".2f"}, {"field": "p", "title": "p", "format": ".3f"}, {"field": "n", "title": both("Number", "Nombre")}]}}])


def told():
    """The share of spoken names a classifier on the residual stream gets right with speakers it has not heard, by model and block."""
    t = table("s_tell", "told")
    return t[t.voice == "spoken"].assign(name=lambda x: x.model.map(MODELS | {"untrained": "MusicGen-medium, untrained"}))


def told_chart(t):
    x = {"field": "block", "type": "quantitative", "title": "Block", "scale": {"domain": [0, 47]}}
    y = {"field": "right", "type": "quantitative", "title": "Names told right", "axis": {"format": "%"}, "scale": {"domain": [0, 1]}}
    names = [*MODELS.values(), "MusicGen-medium, untrained"]
    colour = {"field": "name", "type": "nominal", "title": "Model", "sort": names, "scale": {"domain": names, "range": [*PAINT["scale"]["range"], GREY]}}
    return dict(width=520, height=240, layer=[
        {"data": {"values": [{"guess": float(t.guess.iloc[0])}]}, "mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"y": {"field": "guess", "type": "quantitative"}}},
        {"data": {"values": t[["name", "block", "right"]].to_dict("records")}, "mark": {"type": "line", "point": True}, "encoding": {"x": x, "y": y, "color": colour, "tooltip": [{"field": "name", "title": "Model"}, {"field": "block", "title": "Block"}, {"field": "right", "title": "Told right", "format": ".0%"}]}}])


def asked():
    """Of the clips asked to have a person say an animal's name: how many both taggers hear the animal in, and how many say it, by model and name."""
    clips, labels = table("s_say", "clips"), listing("s_listen", "s_say/labels", RUNS["s_say"])
    own = {n: [labels.index(c) for c in cs] for n, cs in ANIMAL.items()}
    probs = {t: array("s_listen", f"s_say/{t}", RUNS["s_say"]) for t in f.TAGGERS}
    heard = {n: np.all([p[:, at].max(1) > 0.2 for p in probs.values()], 0) for n, at in own.items()}
    clips = clips[clips.group == "animals"]
    return clips.assign(animal=[heard[w][i] for i, w in zip(clips.index, clips.word)], other=[np.mean([heard[n][i] for n in heard if n != w]) for i, w in zip(clips.index, clips.word)],
                        name=[w in s.lower() for w, s in zip(clips.word, clips.said)])


ANIMAL = {"chicken": f.CHICKEN, "turkey": ("Turkey", "Gobble"), "duck": ("Duck", "Quack"), "goose": ("Goose", "Honk"), "crow": ("Crow", "Caw"), "owl": ("Owl", "Hoot"), "pigeon": ("Pigeon, dove", "Coo"),
          "dog": ("Dog", "Bark", "Bow-wow", "Yip", "Howl"), "cat": ("Cat", "Meow", "Purr", "Caterwaul"), "cow": ("Cattle, bovinae", "Moo"), "pig": ("Pig", "Oink"), "sheep": ("Sheep", "Bleat"),
          "horse": ("Horse", "Neigh, whinny", "Clip-clop"), "frog": ("Frog", "Croak"), "insect": ("Insect", "Cricket", "Mosquito", "Fly, housefly", "Buzz")}


def asked_chart(t):
    rows = []
    for (m, w), g in t[t.model != "musicgen-medium"].groupby(["model", "word"]):
        low, high = f.interval(int(g.animal.sum()), len(g))
        rows.append(dict(model=MODELS[m], word=w, share=float(g.animal.mean()), low=low, high=high, count=f"{int(g.animal.sum())} of {len(g)}"))
    order = pd.DataFrame(rows).groupby("word").share.mean().sort_values(ascending=False).index.tolist()
    y, offset = {"field": "word", "type": "nominal", "sort": order, "title": None}, {"field": "model", "type": "nominal"}
    x = lambda c: {"field": c, "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": {"format": "%"}, "title": "Share of clips both taggers hear the animal in"}
    colour = {"field": "model", "type": "nominal", "title": "Model", "scale": {"domain": [MODELS["audiogen"], MODELS["stableaudio"]], "range": ["#4c78a8", "#54a24b"]}}
    return dict(width=360, height={"step": 11}, data={"values": rows}, layer=[
        {"mark": {"type": "rule", "opacity": 0.6}, "encoding": {"y": y, "yOffset": offset, "x": x("low"), "x2": {"field": "high"}, "color": colour}},
        {"mark": {"type": "point", "filled": True, "size": 45, "opacity": 1}, "encoding": {"y": y, "yOffset": offset, "x": x("share"), "color": colour, "tooltip": [{"field": "word", "title": "Name"}, {"field": "model", "title": "Model"}, {"field": "count", "title": "Clips"}]}}])


def taught():
    """For each animal whose written name was kept from its sound: the AUC of its name on the sounds the model was trained on, by arm and route, and on those of the animal its voice came before."""
    t, folds = table("s_teach", "learnt"), listing("s_teach", "given")["folds"]
    before = {w: fold[i - 1] for fold in folds for i, w in enumerate(fold)}  # in the arm crossed, a voice came before the sounds of the animal before it in the fold
    t = t[(t.step == t.step.max()) & (t.group == "fold")]
    out = []
    for arm in ARMS:
        for test, route in ROUTES.items():
            for known, which in ((", trained on", "trained on"), ("", "new")):
                q = t[(t.arm == arm) & (t.test == test + known)].set_index(["name", "thing"]).auc
                out += [dict(arm=arm, voice=ARMS[arm], route=route, sounds=which, name=w, own=float(q[w, w]), before=float(q[w, before[w]])) for w in before]
    return pd.DataFrame(out)


def otherwise():
    """The best mean AUC of the two other wordings that ask for the sound straight away, in a repeat of the arm bridge."""
    t = table("s_teach", "learnt", RUNS["s_teach_asked"])
    t = t[(t.step == t.step.max()) & (t.group == "fold") & (t.name == t.thing) & t.test.isin(["name, as if said, and sound, trained on", "name, said, then an animal, and sound, trained on"])]
    return t.groupby("test").auc.mean().max()


def taught_chart(t):
    t = t[t.sounds == "trained on"]
    y = {"field": "voice", "type": "nominal", "sort": list(ARMS.values()), "title": None, "axis": {"labelLimit": 330}}
    offset = {"field": "route", "type": "nominal", "sort": list(ROUTES.values())}
    x = lambda **k: {"field": "own", "type": "quantitative", "title": "AUC of the written name on its own animal's sounds", "scale": {"domain": [0, 1]}, **k}
    colour = {"field": "route", "type": "nominal", "title": None, "sort": list(ROUTES.values()), "scale": {"domain": list(ROUTES.values()), "range": [COLOUR["other"], COLOUR["chicken"]]}}
    return dict(width=420, height={"step": 22}, data={"values": t.drop(columns="before").to_dict("records")}, layer=[
        {"data": {"values": [{"chance": 0.5}]}, "mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"x": {"field": "chance", "type": "quantitative"}}},
        {"mark": {"type": "point", "filled": True, "size": 30, "opacity": 0.55}, "encoding": {"y": y, "yOffset": offset, "x": x(), "color": colour, "tooltip": [{"field": "name", "title": "Name"}, {"field": "route", "title": "Asked"}, {"field": "own", "title": "AUC", "format": ".2f"}]}},
        {"mark": {"type": "tick", "thickness": 3, "size": 20}, "encoding": {"y": y, "yOffset": offset, "x": x(aggregate="mean"), "color": colour}}])


SPOKEN = ("chicken", "duck", "cow", "cat", "sheep")  # the names whose clips are played


def taught_voices():
    """How the models of the arm bridge say each of SPOKEN, each from the model in which that animal's written name was kept from its sound."""
    said, folds = table("s_teach", "said"), listing("s_teach", "given")["folds"]
    of = {w: i for i, fold in enumerate(folds) for w in fold}
    said = said[(said.arm == "bridge") & said.name.isin(SPOKEN)]
    said = said[[of[w] == i for w, i in zip(said.name, said.fold)]]
    return said.assign(file=[f"bridge-{r.fold}-{r.name}-{r.draw}" for r in said.itertuples(index=False)])


def voices_page(out):
    p = Page(both("Names, voices and sounds in four models", "Noms, voix et sons dans quatre modèles"), 4)
    p.nav()
    at = len(p.parts)
    p.contents()
    clips = table("s_clips_said", "clips")
    said = lambda model, word: " ".join(player(f"audio/said/{x}") for x in clips[(clips.model == model) & (clips.word == word)].sort_values("seed").file)

    p.h2(both("Names for the sounds of animals and instruments", "Noms des sons d'animaux et d'instruments"), "names")
    p.para("I took recordings of animals and instruments, and of people and a synthetic voice saying their names. For each recording I measured how well the model predicted it with each name of its kind in the prompt. For a chicken the prompts were “the sound of a chicken” and “a person saying ‘chicken’”. If the model knows what a chicken is, I'd expect it to find the chickens easiest to predict when I ask for one.")
    p.fig(both("Recordings picked out by their name, in four models", "Enregistrements reconnus par leur nom, dans quatre modèles"), "matched")
    t = matched()
    p.chart(**matched_chart(t))
    p.note(both("AUC is how often a recording of the named thing scores above one of the others, the mean over the names. Grey bars hold 95% of the means I got by shuffling the names.",
                "L'AUC dit à quelle fréquence un enregistrement de la chose nommée obtient un meilleur score qu'un des autres, en moyenne sur les noms. Les barres grises contiennent 95 % des moyennes obtenues en mélangeant les noms."))
    p.para(both("AudioGen-medium and MusicGen-medium have decoders of the same design and size, and both know instruments. I think what they learnt from is the likeliest reason they differ on animals, though their text encoders and codecs differ too. AudioGen-medium may even have learnt from some of these recordings. For spoken names I get much the same as chance everywhere, though Stable Audio 3 Medium does seem to do a little better for animals' names. I think that's a likeness in sound, as its prompt for an insect goes best with voices saying “chicken” and “sheep”.",
                "AudioGen-medium et MusicGen-medium ont des décodeurs de même conception et de même taille, et tous deux connaissent les instruments. Je pense que ce qu'ils ont entendu est la raison la plus probable de leur écart sur les animaux, même si leurs encodeurs de texte et leurs codecs diffèrent aussi. AudioGen-medium a peut-être même appris à partir de certains de ces enregistrements. Pour les noms prononcés, j'obtiens à peu près le hasard partout, même si Stable Audio 3 Medium semble faire un peu mieux pour les noms d'animaux. Je pense que c'est une ressemblance de son, car son prompt pour un insecte va surtout avec des voix qui disent « chicken » et « sheep »."))

    p.h2(both("Spoken names told apart inside the models", "Noms prononcés distingués à l'intérieur des modèles"), "told")
    p.para("A model could hear the words well enough and still not know what they're called. So I trained a simple classifier on each block's [residual stream](model.html#block) to say which name a person is saying, and tried it on people it hadn't heard.")
    p.fig("Spoken names told apart by a classifier on the residual stream", "told")
    ears = told()
    p.chart(**told_chart(ears))
    p.note(f"{ears.clips.iloc[0]:,} one-second clips of people saying {ears.names.iloc[0]} names. The dashed line is a guess. The untrained model is MusicGen-medium with its decoder's weights drawn at random.")
    by = {m: g.set_index("block").right for m, g in ears.groupby("model")}
    large, medium, blank = by["musicgen-large"], by["musicgen-medium"], by["untrained"]
    p.para(f"After its first block I get {large[0]:.0%} of the names right from MusicGen-large, and {large.max():.0%} at block {large.idxmax()}. It learnt from music with the vocals taken out, so I didn't expect it to hear words that well, though some voices may have slipped through. It isn't only that a deep network mixes the sound over time, as an untrained MusicGen-medium "
           f"never gets past {blank.max():.0%} and the trained one reaches {medium.max():.0%}. So it can tell people saying “chicken” from people saying “duck”, and doesn't know that either is called that. I guess what it needs to follow a tune is a good part of what it takes to follow a word.")

    p.h2(both("Requests for a person saying a name", "Demandes d'une personne qui dit un nom"), "asked")
    p.para("I asked three of the models for a person saying each of 34 names. I had a transcriber listen for the name and two sound taggers listen for the animal itself.")
    p.fig("Clips asked for with “a person saying …”", "said")
    p.table(["Name", MODELS["stableaudio"], MODELS["audiogen"]], [[f"“{w}”", said("stableaudio", w), said("audiogen", w)] for w in SPOKEN])
    p.note("The first three clips for each. Powered by Stability AI.")
    a = asked()
    p.fig("Animals heard in clips of a person asked to say their names", "animal")
    p.chart(**asked_chart(a))
    p.note("Lines are 95% intervals. Two taggers, models trained to name sounds, both have to hear the animal.")
    p.para("Nobody says the name in any of the <clips> clips. Stable Audio 3 Medium and AudioGen-medium often give me the animal instead, and hardly ever give me that animal when I ask for another. With Stable Audio 3 Medium it happens most for <most>. My guess is that to both models “sheep” is what a bleat is called, and neither had many captions quoting what someone said to learn from.".replace("<clips>", f"{len(table('s_say', 'clips')):,}")
           .replace("<most>", a[a.model == "stableaudio"].groupby("word").animal.mean().idxmax()))

    p.h2(both("Voices taught to MusicGen-medium", "Voix apprises à MusicGen-medium"), "taught")
    p.para("I trained MusicGen-medium some more on recordings of 15 animals and of people saying their names. I split the animals into three groups of five and trained a model for each group. For the animals in that group I put the name in the prompt only for recordings of people saying it. I put a voice saying the name just before each animal's sound, with the prompt “a person speaking, then an animal”. I tried three other versions, with the voice naming another animal, with silence in its place, and with the animal's name in the prompt for its sound too.")
    p.fig("Sounds picked out by a written name that never came with them", "bridge")
    got = taught()
    p.chart(**taught_chart(got))
    p.note("The rows say what came just before the animal's sound in training. In the last, prompts named the sound as well. Each dot is one of the 15 animals, on sounds the model was trained on. The upright marks are means and the dashed line is chance.")
    p.para("With the written name alone I get close to chance for the animals in the group. Two other ways to ask, such as “a person saying ‘chicken’, then an animal”, do little better (a mean AUC of <other> at most), so any link it makes without speaking is weak. If I have the model say the name first and predict the sound from its voice alone, it picks out the right sounds nearly every time. Where the voice named another animal, the written name gets me that animal's sounds (a mean AUC of <before>), and with silence I get chance. [Language models have much the same trouble](https://arxiv.org/abs/2411.16353) putting together two facts they learnt apart unless they write out the step in between. These are the recordings I taught it with. On new ones neither way does much better than chance, so I think it learnt the recordings more than it learnt what a chicken sounds like."
           .replace("<other>", f"{otherwise():.2f}")
           .replace("<before>", f"{got[(got.arm == 'crossed') & (got.sounds == 'trained on') & (got.route == ROUTES['name, aloud, and sound'])].before.mean():.2f}"))
    voices, every = taught_voices(), table("s_teach", "said")
    p.fig(both("MusicGen-medium asked for a person saying a name, before and after", "MusicGen-medium à qui l'on demande une personne qui dit un nom, avant et après"), "learnt")
    p.table([both("Name", "Nom"), both("Before", "Avant"), both("After", "Après")], [[f"“{w}”", said("musicgen-medium", w), " ".join(player(f"audio/taught/{x}.mp3") for x in voices[voices.name == w].sort_values("draw").file)] for w in SPOKEN])
    p.note(both("The first three clips before, three seconds each, and three one-second clips after.", "Les trois premiers extraits avant, de trois secondes, et trois extraits d'une seconde après."))
    right = pd.Series([n in x.lower() for n, x in zip(every.name, every.said)]).groupby(every.name.to_numpy()).agg(["sum", "count"])
    best = right["sum"].idxmax()
    count = dict(right=int(right["sum"].sum()), said=len(every), best=best, times=int(right["sum"][best]), tries=int(right["count"][best]))
    p.para(both("Before I taught MusicGen-medium the names, it played music when I asked for a person saying one. Afterwards the transcriber hears the right name in {right} of {said} clips over all the names, and “{best}” most of all, in {times} of {tries}.".format(**count),
                "Avant que j'apprenne les noms à MusicGen-medium, il jouait de la musique quand je demandais une personne qui en dit un. Après, le transcripteur entend le bon nom dans {right} extraits sur {said}, tous noms confondus, et surtout « {best} », dans {times} sur {tries}.".format(**count)))

    rest, p.parts = p.parts[at:], p.parts[:at]
    p.para("What a model has heard seems to decide whether it knows an animal's name. [AudioGen-medium picks out animals by name and MusicGen-medium doesn't]{matched}, though they have decoders of the same design. AudioGen-medium learnt from sounds with their names in place of music. MusicGen-large [can tell spoken names apart]{told}, though it learnt from music with the vocals taken out, but it doesn't connect them with the written ones. [None of the three models I asked can say a name]{said}, and two of them often [give me the animal instead]{animal}.")
    p.para("I then taught MusicGen-medium voices. For some animals I gave it the written name only with people saying it, and let it hear the animal only just after someone said its name. [The written name on its own hardly helped it pick out the animal's sound, and having the model say the name first did]{bridge}. That worked for the recordings I taught it with and hardly at all for new ones. It can also [say “chicken” now]{learnt}.")
    p.parts += rest
    p.write(out)
