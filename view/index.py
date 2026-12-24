"""index.html: what chicken music sounds like to MusicGen-large, what the word and the sound are inside it, and clips of each to hear."""

from chicken.words import ANIMALS
from view import figures as f
from view.neurons import scores
from view.page import Page, nth, player
from view.runs import RUNS, table
from view.sources import DIAGRAMS as D

SONGS = ("jamendo_623307_zacapeya", "saint_saens_hens_roosters", "mussorgsky_unhatched_chicks", "hen_cackle_1924", "chicken_reel_1914", "fsd_232495", "fsd_233160")  # those whose licence lets them be played here


def index(path, recordings):
    p = Page("What chicken music sounds like to MusicGen-large", 0)
    p.para("Page 0 | [How MusicGen-large works (page 1)](model.html) | [Neurons (page 2)](neurons.html)")
    p.add("\x04")  # the opening, written last, from what the sections found
    p.contents()

    p.h2("MusicGen-large asked for chicken music", "asked")
    p.para("I asked MusicGen-large, Meta's text-to-music model, for “chicken music” and for the music of other animals. In each column below the clips drew the same random numbers, so "
           "only the word differs between them. None was picked by ear.")
    p.fig("Three clips of each prompt", "grid")
    p.table(["Prompt", "Clips"], [[f"“{f'{a} music'.strip()}”", f.clip("grid", prompt=f"{a} music".strip())] for a in ANIMALS])
    chart, rows = f.birds()
    p.fig("Clips in which an AudioSet tagger hears a chicken", "birds")
    p.chart(**chart)
    p.note("Two models trained to name sounds, each set so that it hears a chicken in 1% of ordinary music. Lines are 95% intervals.")
    p.para("There is no chicken in chicken music. The two taggers hear most real chickens that are as loud as the music around them, and almost none in anything the model made, even when the prompt is "
           "“chickens clucking”.")

    p.h2("Sound of the word chicken", "sound")
    p.para("The word does change the music. I played chicken and fifteen other words in six wordings, such as “a chicken song” and “music for chicken”, and compared what the taggers made of them.")
    p.fig("Sounds that chicken adds or takes away in all six wordings", "wordings")
    p.chart(**f.wordings())
    p.note("Each dot is one wording: chicken's music less the average of the other fifteen words'. The orange line is their mean.")
    p.para("What stays is a small acoustic band, with plucked and bowed strings, a bass and a harmonica. What goes is dubstep, hip hop and rap.")
    like = f.likenesses()
    rank = like.rank(ascending=False).astype(int)
    p.para(f"I then had it play the music of {len(like):,} other words, most of them common nouns drawn at random, and asked whose sounds most like chicken's.")
    p.fig("Words whose music sounds most and least like chicken's", "alike")
    clips = table("s_clips", "clips")
    files = clips[clips.part == "nouns"].set_index("prompt").file
    p.table(["Rank", "Word", "First three clips"], [["", "chicken", player(f"audio/{files['chicken music']}")]] + [[f"{rank[w]:,}", w, player(f"audio/{files[f'{w} music']}")] for w in rank.index if f"{w} music" in files.index], numeric=("Rank",))
    p.note(f"Ranked by the taggers' scores and by CLAP, a model that places sounds and words together. Ranks 9 to 20 are {', '.join(like.index[8:20])}.")
    p.para(f"The nearest is {like.index[0]}. The top of the list reads like a village fair somewhere in central Europe. The other birds are nowhere near: rooster is {nth(rank['rooster'])} and duck {nth(rank['duck'])}.")

    p.h2("Recorded chickens played to the model", "recorded")
    p.para("MusicGen-large can also be played a recording, and asked to go on from it. I gave it three seconds of real animals and let it write the next seven.")
    p.fig("Hen calls", "hens")
    p.diagram(D["hens"])
    p.note("I to K are clucks. Clucks are short bursts, a few to the second.")
    chart, rows = f.going()
    p.fig("Chickens in what the model adds after three seconds of an animal", "going")
    p.chart(**chart)
    p.note("Only the seconds the model wrote are counted. Lines are 95% intervals.")
    p.para("After a real chicken, about a third to a half of what it writes still has a chicken in it. So it can cluck, if it has heard clucking. Telling it “chickens clucking” doesn't help: after all four animals that "
           "prompt pulls it back towards music.")
    went = clips[clips.part == "continued"]
    names = {r["file"].removeprefix("fsd_").removesuffix(".wav"): r for r in recordings if r["file"].startswith("fsd_")}
    p.fig("Three seconds of a recorded chicken, then seven of the model's", "clucks")
    p.table(["Recording", "No prompt", "“chickens clucking”"], [
        [f"[{names[i]['what']}]({names[i]['source_page']}), {names[i]['performer']}, {names[i]['licence']}", *(player(f"audio/{went.file[(went.recording == i) & (went.prompt == q)].iloc[0]}") for q in ("", "chickens clucking"))]
        for i in went.recording.unique()])
    chart, probe, marks = f.heard_by_block()
    p.para("It can also tell a chicken when it hears one. I trained a simple readout of the residual stream to pick chickens out from other animals, and tried it on recordings from other collections.")
    p.fig("Chickens told from other animals by the residual stream", "probe")
    p.chart(**chart)
    p.note("Learned on AudioSet, tried on ESC-50 and FSD50K. The dashed lines are the same task from a few measures of the signal, and from the taggers, which were taught the sound.")
    p.para("The readout gets better over the first twenty blocks, well past what the signal alone gives.")

    p.h2("Words and recordings of the same thing", "meet")
    p.para("So the model knows the word, and it knows the sound. I wanted to see if it knows they go together. For fourteen animals I took what the word adds to the residual stream, and asked whether that direction "
           "picks out recordings of the same animal. A music model ought to know instruments both ways, so I ran nineteen of them too.")
    chart, lines, bands = f.met()
    p.fig("Recordings picked out by the direction of their own word", "met")
    p.chart(**chart)
    p.note("Mean over the animals or the instruments. 0.5 is chance, and the shaded bands hold 95% of what shuffled names give.")
    p.para("For instruments the two meet, from about the twelfth block on. For animals they never do. The word chicken and the sound of a chicken are both in there, and nothing joins them.")

    p.h2("Blocks at which chicken enters the music", "enter")
    p.para("The prompt reaches the music through cross-attention, which every one of the 48 blocks has. To see which of them matter, I played “duck music” but let a few blocks read “chicken music” instead, and measured how far that took the clip from duck's "
           "music to chicken's. I did the same from “piano music” to “guitar music”.")
    six = f.entered(RUNS["s_enter"], RUNS["s_enter"])
    p.fig("Six blocks reading the second prompt while the rest read the first", "six")
    p.chart(**f.entering(six, 6, {"chicken music": "Duck to chicken", "guitar music": "Piano to guitar"}))
    p.note("100% is where every block reads the second prompt. Lines are 95% intervals.")
    left = six[(six.pair == "chicken music") & (six.kind == "but") & (six.layer == 18)].share.iloc[0]
    p.para(f"Blocks 18 to 23 are enough to turn duck's music into chicken's. Guitar isn't like that, and no six blocks get far with it. The other blocks can partly cover for those six, though: with everything but them reading chicken, the music still goes {left:.0%} of the way.")
    p.add("\x05")

    p.h2("Chicken's nearest nouns inside the model", "near")
    p.para("Here nobody chose the words. I took the 5,000 most common English nouns, put each through six wordings over the same music, and looked at which ones move the model the way chicken does.")
    chart, large = f.kinds()
    p.fig("Kinds of noun among chicken's twenty nearest, by block", "kinds")
    p.chart(**chart)
    p.note(f"Kinds are WordNet's. Of all 5,000 nouns, {large['animal']:.0%} are animals and {large['food or plant']:.0%} food or plants.")
    p.fig("Chicken's nearest nouns", "nearest")
    p.table(["Where", "Nearest first"], f.near())
    p.para("T5 already puts chicken among birds and meat, and the model keeps that for its first thirty blocks. After that the animals thin out, and it sits with helicopters, clowns, poker and soap. My guess is that by then the model cares "
           "about what to play, and chicken is filed under things that are a bit silly.")

    p.h2("Chicken shops and UK genres", "shops")
    p.para("I also chose some groups of my own, before looking at any of this. One was chicken shops, which in London go with grime and drill, from [Junior Spesh](https://replay.bfi.org.uk/video/47d270d9-36bf-5ae4-a45e-9723b3607aaa) to "
           "[Chicken Shop Date](https://www.dazeddigital.com/music/article/34611/1/fried-chicken-and-flirting-with-the-uks-biggest-grime-mcs). The question is only what the model picked up from its captions. "
           "That link has also been [used against Black Londoners](https://www.dazeddigital.com/politics/article/45633/1/uk-government-launches-bizarre-anti-knife-crime-chicken-box-campaign-morleys), so three other shops stand beside it.")
    chart, _ = f.shops()
    p.fig("Nearness of four shops to five genres", "shops")
    p.chart(**chart)
    p.note("Each number is the share of 5,000 nouns that are further from the genre than the shop is.")
    p.para("Chicken shops are fairly close to UK drill, but so are fish and chip shops, and kebab shops are closer. Coffee shops are mostly the furthest. It looks like something about takeaways, and nothing about chicken.")

    p.h2("Animals added to plain music", "steer")
    p.para("To hear what the model's own idea of a chicken sounds like, I added directions to the residual stream while it played “music”. One is the word's. The others come from recordings.")
    chart, _ = f.pushed()
    p.fig("Sounds heard when a direction is added", "pushed")
    p.chart(**chart)
    p.note("Strength 1 is how far one piece of music is from the average piece. A clip counts where both taggers hear the sound.")
    show = [("sound", "chicken", 28, 1.0, "Recorded chicken, block 28, strength 1"), ("sound", "chicken", 28, 2.0, "Recorded chicken, block 28, strength 2"), ("sound", "crow", 20, 4.0, "Recorded crow, block 20, strength 4"),
            ("word", "chicken", 20, 2.0, "The word chicken, block 20, strength 2"), ("random", "", 20, 4.0, "A random direction, block 20, strength 4")]
    p.fig("“music” with a direction added", "pushes")
    p.table(["Added", "Three clips"], [["Nothing", f.clip("grid", prompt="music")]] + [[name, f.clip("steered", kind=k, word=w, layer=b, strength=s)] for k, w, b, s, name in show])
    p.para("Adding a recorded crow gives something crow-like. Adding a recorded chicken gives an alarm clock. I think that's fair: played to this model, a cluck is a short, close, pitched blip, and the nearest thing it knows how to "
           "make is a beep. The word on its own does very little.")

    p.h2("Chickencore", "core")
    p.para("Genres get named by putting -core on the end of something, from hardcore and metalcore to digicore and [Farmcore](https://www.shazam.com/en-gb/song/1864928449/farmcore/music-video). I couldn't find a chickencore, so I asked for one. I put -core on 36 words, some of "
           "them real genres, and also -wave, as in chillwave, to see if the ending matters.")
    p.fig("Music with a suffix", "core")
    say = {"": "", "core": "core", "-core": "-core", "wave": "wave"}
    p.table(["Word", "Plain", "-core", "Hyphen and core", "-wave"], [[w, *(f.clip("core", word=w, suffix=x, seed=0) for x in say)] for w in ("chicken", "clown", "farm", "duck", "digi", "metal", "night", "hard")])
    p.note("The first clip of each, all from the same random numbers.")
    p.fig("Sounds that a suffix adds to chicken's music or takes away", "cored")
    p.chart(**f.cored())
    p.note("The music classes that chickencore moves most, with techno and heavy metal.")
    p.para("Chickencore is disco. It gets drums, funk and a dance beat, loses the organ, and keeps little of what made it chicken. Heavy metal hardly moves. Chickenwave comes out much the same, so I think the model mostly hears that this is meant to be a modern genre. It does know "
           "metalcore and nightcore when it sees them.")

    p.h2("Neurons for chicken", "neurons")
    reads, score = scores()
    owned = table("s_neurons", "owned")
    mine = int(owned.high[owned.word == "chicken"].iloc[0] + owned.low[owned.word == "chicken"].iloc[0])
    p.para("Nick Cammarata's [Neural Networks Are Already Clean](https://already-clean.goodfire.com/essay.md) argues that single neurons mean more than they get credit for, if the whole range of each is read. So I looked for a chicken neuron among all "
           f"393,216. {'None' if not mine else mine} has chicken among its top 25 nouns in every wording. That isn't odd here, as half of all nouns have none.")
    p.para("I took the 24 neurons closest to the word, the 24 closest to the recordings and 24 at random. A model that knew nothing of the project read each one's whole range, said what it does, and was tested on pairs it hadn't seen.")
    p.fig("Blind readings tested on unseen pairs", "reads")
    p.table(["Neurons", "Words, own neuron", "Words, another neuron", "Clips, own neuron", "Clips, another neuron"],
            [[name, *(f"{score.loc[by, c]:.0%}" for c in ("words", "other_words", "clips", "other_clips"))] for by, name in (("word", "Closest to the word"), ("sound", "Closest to the recordings"), ("random", "At random"))],
            numeric=("Words, own neuron", "Words, another neuron", "Clips, own neuron", "Clips, another neuron"))
    p.note("Share of pairs where the reading picks the item that drives the neuron higher. Chance is 50%.")
    p.para("The neurons near the recordings are one family. Their readings work about as well on each other, and they get called “fowl and dog calls”, “chicken clucking” or “theremin”. The ones near the word mostly get “no clear pattern”, "
           "about as often as the random ones. The full lists are on [page 2](neurons.html).")

    p.h2("Chicken music that people made", "people")
    p.para("Composers have been imitating hens for a few hundred years. I played some of it to the model, along with a folk song that has real chickens in it, and let it go on for ten seconds.")
    played = table("s_play", "played").set_index("name")
    about = {r["extract"].removesuffix("_extract.wav"): r for r in recordings}
    p.fig("Recordings, and how the model goes on from them", "played")
    p.table(["Recording", "Five seconds of it, then ten of the model's", "Chicken-like, inside the model"], [
        [f"[{about[n]['title'] or about[n]['what']}]({about[n]['source_page']}), {about[n]['performer']}{', ' + str(about[n]['year']) if about[n]['year'] else ''}. [{about[n]['licence'].split(' (')[0]}]({about[n]['licence_url']})",
         player(f"audio/played/{n}-0.mp3"), f"{played.place[n]:.0%}"] for n in SONGS], numeric=("Chicken-like, inside the model",))
    others = ("rameau_la_poule_meyer", "haydn_83_mvt1_heiller")
    p.note("The last column is the share of the model's ordinary clips that lie lower along the direction of recorded chickens. Not played here for their licences: "
           + ", ".join(f"[{about[n]['title']}]({about[n]['source_page']}) at {played.place[n]:.0%}" for n in others) + ".")
    p.para("Real chickens come out near the top. Mussorgsky's chicks and Saint-Saëns' hens are close behind. Rameau's hen is less so, and Haydn's, which is only called that for one theme, is no more chicken-like than any other music.")

    p.h2("Stable Audio 3, which has heard chickens", "second")
    p.para("MusicGen-large learnt from music with the vocals taken out, so it may hardly have heard a chicken. Stable Audio 3 Medium came out in May 2026 and works differently: it starts from noise and cleans it up. It was also trained on Freesound, whose "
           "[list of recordings](https://info.stability.ai/attributions) has several hundred with a chicken word in the title or the name of whoever made them.")
    p.fig("Clips with a chicken in them, by model", "models")
    chart, rows = f.both_models()
    p.chart(**chart)
    p.note("Lines are 95% intervals.")
    p.para("It clucks and crows when asked to. It also puts chickens into music, as long as the prompt says more than “chicken music”, which on its own gets none here either.")
    p.fig("Clips from Stable Audio 3", "models_clips")
    p.table(["Prompt", "First three", "First three with a chicken"], [[f"“{q}”", f.clip("second", prompt=q), f.clip("heard", prompt=q) if ((clips.part == "heard") & (clips.prompt == q)).any() else ""]
            for q in ("chicken music", "chicken music, UK drill beat", "banjo chicken chase music", "funky chicken music", "rooster music", "chickens clucking")])
    p.para("Then I ran the same test as before, of whether a word points at recordings of its own thing.")
    chart, lines, bands = f.met(RUNS["s_second"], 23, 0.82)
    p.fig("Recordings picked out by the direction of their own word, in Stable Audio 3", "met_second")
    p.chart(**chart)
    p.note("As in the figure for MusicGen-large. This model has 24 blocks, and was read on clips that were half noise.")
    p.para("Here the animals meet their sounds as well, in the first half of the model, though less strongly than the instruments do. The two models differ in more than what they heard, so I can't say for sure that's the reason. But it fits: a model that has heard chickens knows what the word is for.")

    at = p.parts.index("\x04")
    rest, p.parts = [x for x in p.parts[at + 1 :] if x != "\x05"], p.parts[:at]
    p.para("I wanted to know what “chicken” means inside a music model, and what it sounds like. The model is MusicGen-large, and all the clips here are its own unless they say otherwise.")
    p.para(f"Chicken music has no chicken in it ({{birds}}). It's a small acoustic band, plucky and old-fashioned ({{wordings}}), and out of {len(like):,} words the one whose music it's closest to is {like.index[0]} ({{alike}}).")
    p.para("The model does know what a chicken sounds like. Played a real one, it can carry on clucking ({going}). But it doesn't connect that sound to the word. It makes that connection for instruments, and for none of the "
           "fourteen animals I tried ({met}). Its own idea of the sound, turned up in plain music, comes out as an alarm clock ({pushed}).")
    p.para("A newer model that was trained on recordings of chickens does make the connection ({met_second}), and can be asked for chicken drill ({models_clips}). Chickencore, meanwhile, is disco ({cored}).")
    p.parts += rest
    p.write(path)
