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
    y = {"field": "right", "type": "quantitative", "title": "Spoken names classified correctly", "axis": {"format": "%"}, "scale": {"domain": [0, 1]}}
    names = [*MODELS.values(), "MusicGen-medium, untrained"]
    colour = {"field": "name", "type": "nominal", "title": "Model", "sort": names, "scale": {"domain": names, "range": [*PAINT["scale"]["range"], GREY]}}
    return dict(width=520, height=240, layer=[
        {"data": {"values": [{"guess": float(t.guess.iloc[0])}]}, "mark": {"type": "rule", "color": GREY, "strokeDash": [5, 4]}, "encoding": {"y": {"field": "guess", "type": "quantitative"}}},
        {"data": {"values": t[["name", "block", "right"]].to_dict("records")}, "mark": {"type": "line", "point": True}, "encoding": {"x": x, "y": y, "color": colour, "tooltip": [{"field": "name", "title": "Model"}, {"field": "block", "title": "Block"}, {"field": "right", "title": "Correct", "format": ".0%"}]}}])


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
                out += [dict(arm=arm, voice=ARMS[arm], route=route, sounds=which, name=w, own=float(q[w, w]), wrong=before[w], before=float(q[w, before[w]])) for w in before]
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
    return dict(width=420, height={"step": 22}, data={"values": t.drop(columns=["wrong", "before"]).to_dict("records")}, layer=[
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
    p = Page(both("Written and spoken names in four audio models", "Noms écrits et prononcés dans quatre modèles audio"), 4)
    p.nav()
    at = len(p.parts)
    p.contents()
    clips = table("s_clips_said", "clips")
    said = lambda model, word: " ".join(player(f"audio/said/{x}") for x in clips[(clips.model == model) & (clips.word == word)].sort_values("seed").file)

    p.h2(both("Recordings matched to written names", "Enregistrements associés aux noms écrits"), "names")
    p.para("I took recordings of animals and instruments, and of people and a synthetic voice saying their names. For each recording of an animal I measured how well the model predicted it with each of the animals' names in the prompt, and I did the same for the instruments and for the voices. For a chicken the prompts were “the sound of a chicken” and “a person saying ‘chicken’”. If the model knows what a chicken is, I'd expect it to find the chickens easiest to predict when I ask for one.")
    p.fig(both("Recordings picked out by their written name, by model and kind of recording", "Enregistrements reconnus par leur nom écrit, par modèle et par type d'enregistrement"), "matched")
    t = matched()
    p.chart(**matched_chart(t))
    p.note(both("For each name, AUC is how often a recording that goes with it scores above one that goes with another name. Each dot is the mean over the names, and 0.5 is chance. Grey bars hold 95% of the means I got by shuffling the names.",
                "Pour chaque nom, l'AUC dit à quelle fréquence un enregistrement qui lui correspond obtient un meilleur score qu'un enregistrement qui correspond à un autre nom. Chaque point est la moyenne sur les noms, et 0,5 correspond au hasard. Les barres grises contiennent 95 % des moyennes obtenues en mélangeant les noms."))
    p.para(both("All four models pick out instruments by name. On animals, MusicGen-medium and MusicGen-large do about as well as they would with the names shuffled, while AudioGen-medium does as well as it did on instruments. AudioGen-medium and MusicGen-medium have decoders of the same design and size, so I think what they learnt from is the likeliest reason they differ. MusicGen-medium learnt from music, and AudioGen-medium from recordings of sounds with their names. "
                "Their text encoders and codecs differ too, though, and AudioGen-medium may even have learnt from some of these recordings. Stable Audio 3 Medium learnt from music and sound effects, and falls in between on animals. For spoken names I get much the same as chance everywhere, though Stable Audio 3 Medium does seem to do a little better for animals' names. I think that's a likeness in sound, as its prompt for an insect goes best with voices saying “chicken” and “sheep”.",
                "Les quatre modèles reconnaissent les instruments par leur nom. Pour les animaux, MusicGen-medium et MusicGen-large font à peu près comme si les noms étaient mélangés, alors qu'AudioGen-medium fait aussi bien que pour les instruments. AudioGen-medium et MusicGen-medium ont des décodeurs de même conception et de même taille, et je pense donc que ce qu'ils ont entendu est la raison la plus probable de leur écart. MusicGen-medium a appris à partir de musique, et AudioGen-medium à partir d'enregistrements de bruits et de leurs noms. "
                "Mais leurs encodeurs de texte et leurs codecs diffèrent aussi, et AudioGen-medium a peut-être même appris à partir de certains de ces enregistrements. Stable Audio 3 Medium a appris à partir de musique et de bruitages, et se situe entre les deux pour les animaux. Pour les noms prononcés, j'obtiens à peu près le hasard partout, même si Stable Audio 3 Medium semble faire un peu mieux pour les noms d'animaux. Je pense que c'est une ressemblance de son, car son prompt pour un insecte va surtout avec des voix qui disent « chicken » et « sheep »."))

    p.h2(both("Classification of spoken names from the residual stream", "Classification des noms prononcés à partir du flux résiduel"), "told")
    p.para("The written name hardly helps these models predict a voice saying it, but they might still tell one spoken name from another. Each block of a model passes a list of numbers on to the next, called the [residual stream](model.html#block). I trained a linear classifier on those numbers to say which name a person is saying, then tried it on people it hadn't heard.")
    p.fig("Accuracy of spoken name classification on new speakers, by model and block", "told")
    ears = told()
    p.chart(**told_chart(ears))
    p.note(f"{ears.clips.iloc[0]:,} one-second clips of people saying {ears.names.iloc[0]} names. The dashed line is a guess. The untrained model is MusicGen-medium with its decoder's weights drawn at random.")
    by = {m: g.set_index("block").right for m, g in ears.groupby("model")}
    large, medium, blank = by["musicgen-large"], by["musicgen-medium"], by["untrained"]
    p.para(f"After its first block I get {large[0]:.0%} of the names right from MusicGen-large, and {large.max():.0%} after block {large.idxmax()}. I didn't expect to do so well, because it learnt from music with the vocals taken out, though some voices may have slipped through. Some of this comes from training, as with random weights MusicGen-medium never gets me past {blank.max():.0%} and with its trained ones I reach {medium.max():.0%}. "
           "I'm less sure what use the models make of it, as they don't match the voice to the written name. I guess some of what MusicGen-large learnt for following a tune also works for following a word.")

    p.h2(both("Prompts for a person saying a name", "Prompts demandant une personne qui dit un nom"), "asked")
    p.para("I asked MusicGen-medium, AudioGen-medium and Stable Audio 3 Medium for a person saying each of 34 names of animals and instruments. I had a transcriber listen for the name. For the animals, two sound taggers (models trained to name sounds) also listened for the animal itself.")
    p.fig("Clips from Stable Audio 3 Medium and AudioGen-medium for “a person saying …”", "said")
    p.table(["Name", MODELS["stableaudio"], MODELS["audiogen"]], [[f"“{w}”", said("stableaudio", w), said("audiogen", w)] for w in SPOKEN])
    p.note("The first three clips for each name and model. Powered by Stability AI.")
    a = asked()
    p.fig("Clips with the animal's sound in them when the prompt is for a person saying its name", "animal")
    p.chart(**asked_chart(a))
    p.note("Share of clips in which both taggers hear the animal. Lines are 95% intervals.")
    p.para("The transcriber didn't hear the name I asked for in any of the <clips> clips. With Stable Audio 3 Medium and AudioGen-medium, both taggers hear the animal itself in about a third of the clips, and hardly ever hear it when I ask for another animal. With MusicGen-medium they never do. With Stable Audio 3 Medium it depends a lot on the name, and happens most for “<most>”. "
           "My guess is that these two models take “sheep” in a prompt to mean the noise a sheep makes, and that few of the captions they learnt from quoted what someone said.".replace("<clips>", f"{len(table('s_say', 'clips')):,}")
           .replace("<most>", a[a.model == "stableaudio"].groupby("word").animal.mean().idxmax()))

    p.h2(both("MusicGen-medium taught animal names through speech", "Noms d'animaux appris à MusicGen-medium par la parole"), "taught")
    p.para("I trained MusicGen-medium some more on recordings of 15 animals, and of people and synthetic voices saying their names. I split the animals into three groups of five and trained a model for each group. For the five in its group, the written name was only ever in the prompt for a voice saying it. The model heard those five animals only just after a voice said their name, with the prompt “a person speaking, then an animal”. For the other ten the name was in the prompt for the animal's sound too.")
    p.para("I also trained three other versions, with the voice naming another of the five, with silence in place of the voice, and with the written name in the prompt for the animal's sound. I then measured how well each model predicted the animals' sounds in two ways. In one it gets the written name alone. In the other it says the name first, and predicts the sound from its own voice with the written name taken away.")
    p.fig("Animal sounds picked out by MusicGen-medium from the written name alone and after saying it", "bridge")
    got = taught()
    p.chart(**taught_chart(got))
    p.note("The rows say what came just before the animal's sound in training. In the last, prompts named the sound as well. Each dot is one of the 15 animals, on recordings the model was trained on. The upright marks are means over the animals and the dashed line is chance.")
    crossed = got[(got.arm == "crossed") & (got.sounds == "trained on") & (got.route == ROUTES["name, aloud, and sound"])]
    p.para("On the recordings I taught it with, the written name alone gets me little better than chance. Two other prompts that ask for the sound straight away, such as “a person saying ‘chicken’, then an animal”, do little better (a mean AUC of <other> at most). If the model says the name first, it picks out the right sounds nearly every time. Where the voice named another animal in training, saying the name first gets me that other animal's sounds (a mean AUC of <before>). “Chicken” came before the sound of <wrong>, for example, and that is what it now picks out. With silence I get chance either way. "
           "This is a lot like [an experiment with language models](https://arxiv.org/abs/2411.16353), which learnt two facts separately and could only put them together when they wrote out the step in between.".replace("<other>", f"{otherwise():.2f}")
           .replace("<before>", f"{crossed.before.mean():.2f}").replace("<wrong>", crossed.set_index("name").wrong["chicken"] + "s"))
    p.para("On new recordings none of the versions does much better than chance, whichever way I ask. That includes the one that had the written name with the animal's sound, which gets the recordings I taught it with almost perfectly. So I think it learnt those recordings more than it learnt what a chicken sounds like.")
    voices, every = taught_voices(), table("s_teach", "said")
    p.fig(both("MusicGen-medium asked for a person saying a name, before and after training on voices", "MusicGen-medium à qui l'on demande une personne qui dit un nom, avant et après l'entraînement sur des voix"), "learnt")
    p.table([both("Name", "Nom"), both("Before", "Avant"), both("After", "Après")], [[f"“{w}”", said("musicgen-medium", w), " ".join(player(f"audio/taught/{x}.mp3") for x in voices[voices.name == w].sort_values("draw").file)] for w in SPOKEN])
    p.note(both("The first three clips before, three seconds each, and three one-second clips after.", "Les trois premiers extraits avant, de trois secondes, et trois extraits d'une seconde après."))
    right = pd.Series([n in x.lower() for n, x in zip(every.name, every.said)]).groupby(every.name.to_numpy()).agg(["sum", "count"])
    best = right["sum"].idxmax()
    count = dict(right=int(right["sum"].sum()), said=len(every), best=best, times=int(right["sum"][best]), tries=int(right["count"][best]))
    p.para(both("Before I taught MusicGen-medium the names, it played music when I asked for a person saying one. Afterwards the transcriber hears the right name in {right} of {said} clips over all the names, and “{best}” most of all, in {times} of {tries}.".format(**count),
                "Avant que j'apprenne les noms à MusicGen-medium, il jouait de la musique quand je demandais une personne qui en dit un. Après, le transcripteur entend le bon nom dans {right} extraits sur {said}, tous noms confondus, et surtout « {best} », dans {times} sur {tries}.".format(**count)))

    rest, p.parts = p.parts[at:], p.parts[:at]
    p.para("I wanted to know whether models that make audio from a written prompt know what a name like “chicken” stands for, as an animal's sound and as a spoken word. [AudioGen-medium picks out animals by their written name about as well as it does instruments, while MusicGen-medium and MusicGen-large do about as well as chance on animals]{matched}. I think that comes down to what each of them heard in training. [I can tell quite well which name a person is saying from MusicGen-large's residual stream]{told}, "
           "though it learnt from music with the vocals taken out. It doesn't match the voice to the written name. When I asked three of the models for a person saying a name, [a transcriber never heard the name]{said}, while [Stable Audio 3 Medium and AudioGen-medium often gave me the animal instead]{animal}.")
    p.para("I then tried teaching MusicGen-medium what a name stands for by way of speech. For some animals I gave it the written name only with voices saying it, and let it hear the animal only just after a voice said its name. [The written name on its own hardly helped it pick out the animal's sound, and having the model say the name first did]{bridge}. That worked for the recordings I taught it with and hardly at all for new ones. It can also [say “chicken” now, most of the time]{learnt}.")
    p.parts += rest
    p.write(out)
