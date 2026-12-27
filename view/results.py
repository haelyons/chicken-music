"""results.html: what chicken music sounds like to MusicGen-large, what the word and the sound are inside it, and clips of each to hear."""

import pandas as pd

from chicken.words import ANIMALS
from view import figures as f
from view.neurons import scores
from view.page import Page, both, nth, player
from view.runs import RUNS, table
from view.sources import DIAGRAMS as D

SONGS = ("jamendo_623307_zacapeya", "saint_saens_hens_roosters", "mussorgsky_unhatched_chicks", "hen_cackle_1924", "chicken_reel_1914", "fsd_232495", "fsd_233160")  # those whose licence lets them be played here


def results_page(out, recordings):
    p = Page(both("Chicken music in MusicGen-large", "La musique de poulet dans MusicGen-large"), 1)
    p.nav()
    p.para("I wanted to know what “chicken” means inside a music model, and what it sounds like. The model is MusicGen-large, and all the clips here are its own unless they say otherwise.")
    clips = table("s_clips", "clips")
    p.contents()

    p.h2(both("Prompts for chicken, duck and cow music", "Prompts de musique de poulet, de canard et de vache"), "asked")
    p.para("I asked MusicGen-large, Meta's text-to-music model, for “chicken music” and for the music of other animals. I used the same random numbers for each clip in a column, so only the word differs between them. I didn't pick any by ear.")
    p.fig(both("Three clips each of chicken, duck and cow music, and of plain music", "Trois extraits de musique de poulet, de canard, de vache et de musique tout court"), "grid")
    p.table(["Prompt", both("Clips", "Extraits")], [[f"“{f'{a} music'.strip()}”", f.clip("grid", prompt=f"{a} music".strip())] for a in ANIMALS])
    p.note(both("Click on a waveform to play the clip from there. Its height is relative to the loudest moment of that clip.", "Cliquez sur une forme d'onde pour écouter l'extrait à partir de cet endroit. Sa hauteur est relative au moment le plus fort de l'extrait."))
    chart, _ = f.birds()
    p.fig("Chickens heard by two sound taggers, in real and generated clips", "birds")
    p.chart(**chart)
    p.note("Taggers are models trained to name sounds. I set each to hear a chicken in 1% of ordinary music. Lines are 95% intervals.")
    p.para("The taggers hear most real chickens that are as loud as the music around them. In what MusicGen-large made they hear almost none, even when the prompt is “chickens clucking”.")

    p.h2(both("Music for chicken against other words", "Musique de « chicken » comparée à celle d'autres mots"), "sound")
    p.para("I tried chicken and fifteen other words in prompts for MusicGen-large. I used six wordings for each, such as “a chicken song” and “music for chicken”, and compared the taggers' scores.")
    p.fig(both("Sounds that chicken adds or takes away in all six wordings", "Sons que « chicken » ajoute ou enlève dans les six formulations"), "wordings")
    p.chart(**f.wordings())
    p.note(both("Each dot is one wording: the average score of chicken's clips less that of the other fifteen words' clips, in log odds. The orange line is the mean of the six.",
                "Chaque point est une formulation : le score moyen des extraits de « chicken » moins celui des extraits des quinze autres mots, en log-cote. Le trait orange est la moyenne des six."))
    p.para(both("The word does change the music. With chicken I get a small acoustic band, with plucked and bowed strings, a bass and a harmonica. I get less dubstep, hip hop and rap than with the other words.",
                "Le mot change bien la musique. Avec « chicken », j'obtiens un petit groupe acoustique, avec des cordes pincées et frottées, une basse et un harmonica. J'ai moins de dubstep, de hip-hop et de rap qu'avec les autres mots."))
    like = f.likenesses()
    rank = like.rank(ascending=False).astype(int)
    p.para(f"I then had MusicGen-large play the music of {len(like):,} other words, most of them common nouns drawn at random. I wanted to know which word gave me music most like chicken's.")
    p.fig("Words whose music sounds most and least like chicken's", "alike")
    files = clips[clips.part == "nouns"].set_index("prompt").file
    p.table(["Rank", "Word", "First three clips"], [["", "chicken", player(f"audio/{files['chicken music']}")]] + [[f"{rank[w]:,}", w, player(f"audio/{files[f'{w} music']}")] for w in rank.index if f"{w} music" in files.index], numeric=("Rank",))
    p.note(f"I ranked the words by the taggers' scores and by CLAP, a model that represents sounds and words in the same space. Ranks 9 to 20 are {', '.join(like.index[8:20])}.")
    p.para(f"The nearest is {like.index[0]}. The top of the list reads like a village fair somewhere in central Europe. Rooster comes {nth(rank['rooster'])} and duck {nth(rank['duck'])}.")

    p.h2(both("Continuations of recorded chickens", "Suites d'enregistrements de poules"), "recorded")
    p.para("I can also ask MusicGen-large to carry on from a recording. I played it three seconds of real animals and let it write the next seven.")
    p.fig("Hen calls", "hens")
    p.diagram(D["hens"])
    p.note("I to K are clucks, short bursts that come a few to the second.")
    chart, _ = f.going()
    p.fig("Chickens in the model's continuations of animals and of music", "going")
    p.chart(**chart)
    p.note("Only the seconds the model wrote are counted. Lines are 95% intervals.")
    p.para("After a real chicken, about a third to a half of what it writes still has a chicken in it. So it can cluck if it's heard clucking, though telling it “chickens clucking” doesn't help.")
    went = clips[clips.part == "continued"]
    names = {r["file"].removeprefix("fsd_").removesuffix(".wav"): r for r in recordings if r["file"].startswith("fsd_")}
    p.fig("Recorded chickens continued with no prompt and with “chickens clucking”", "clucks")
    p.table(["Recording", "No prompt", "“chickens clucking”"], [
        [f"[{names[i]['what']}]({names[i]['source_page']}), {names[i]['performer']}, {names[i]['licence']}", *(player(f"audio/{went.file[(went.recording == i) & (went.prompt == q)].iloc[0]}") for q in ("", "chickens clucking"))]
        for i in went.recording.unique()])
    p.note("The first three seconds are the recording.")
    chart, _, _ = f.heard_by_block()
    p.para("At each step MusicGen-large keeps a list of numbers for the music so far, called the [residual stream](model.html#block). I trained a simple classifier on those numbers to tell chickens from other animals, then tried it on recordings from other collections.")
    p.fig("Chickens told from other animals by a classifier on the residual stream", "probe")
    p.chart(**chart)
    p.note("Trained on AudioSet and tested on ESC-50 and FSD50K. The score, AUC, is how often a chicken is ranked above another animal. The dashed lines are the same task from a few measurements of the audio alone, and from the taggers, which were taught the sound.")
    p.para("What it takes to tell a chicken is in there. The classifier gets better over the first twenty blocks, well past what I get from the audio measurements alone.")

    p.h2(both("Names and sounds of animals and instruments", "Noms et sons d'animaux et d'instruments"), "meet")
    p.para("So the word does something in the model, and so does the sound. I wanted to see if it knows they go together. For each of fourteen animals I measured what its name in the prompt adds to the residual stream, and used the direction of that change to pick out "
           "recordings of the same animal. I'd expect a music model to know instruments both ways, so I tried nineteen of them too.")
    chart, _, _ = f.met()
    p.fig(both("Recordings picked out by the direction of their own name, in MusicGen-large", "Enregistrements reconnus grâce à la direction de leur propre nom, dans MusicGen-large"), "met")
    p.chart(**chart)
    p.note(both("The score, AUC, is how often a recording of the named thing is ranked above one of the others. Lines are its mean over the animals and over the instruments, where 0.5 is chance. The shaded bands hold 95% of the means I got when I shuffled the names.",
                "Le score, l'AUC, dit à quelle fréquence un enregistrement de la chose nommée est classé au-dessus d'un enregistrement des autres. Les lignes en sont la moyenne sur les animaux et sur les instruments, et 0,5 correspond au hasard. "
                "Les bandes colorées contiennent 95 % des moyennes que j'ai obtenues en mélangeant les noms."))
    first, second = f.named(), f.named(RUNS["s_second"])
    best = lambda n, of="of the": f"{(n == 1).sum()} {of} {len(n)}"
    place = int(first["animals"]["chicken"])
    p.para(both(f"From about the twelfth block on, an instrument's name helps to pick out recordings of it. On average an animal's name doesn't. Over all the blocks, chicken's name is only the {nth(place)} best of the fourteen at picking out chickens. "
                f"The right name is the best one for {best(first['instruments'])} instruments, and for {best(first['animals'])} animals. Guessing would get about one of each.",
                f"À partir du douzième bloc environ, le nom d'un instrument aide à en reconnaître les enregistrements. En moyenne, celui d'un animal n'aide pas. Sur l'ensemble des blocs, « chicken » n'est que le {'1er' if place == 1 else f'{place}e'} meilleur nom sur quatorze pour reconnaître les poules. "
                f"Le bon nom est le meilleur pour {best(first['instruments'], 'des')} instruments, et pour {best(first['animals'], 'des')} animaux. Au hasard, on en aurait à peu près un de chaque."))

    p.h2(both("Prompt swaps by block", "Échanges de prompts par bloc"), "enter")
    p.para("Each of MusicGen-large's 48 blocks reads the prompt through cross-attention. To see which blocks matter, I asked for “duck music” and let a few blocks read “chicken music” instead. I measured how far the clips went from duck's music towards chicken's. I did the same starting from kitchen and "
           "from cow, and going from piano to guitar.")
    swaps = {"chicken music": "Duck to chicken", "kitchen music > chicken music": "Kitchen to chicken", "cow music > chicken music": "Cow to chicken", "guitar music": "Piano to guitar"}
    six = pd.concat([f.entered(RUNS[r], RUNS[r]) for r in ("s_enter", "s_enter_more")])
    p.fig("Prompt swaps in six blocks at a time", "six")
    p.chart(**f.entering(six, 6, swaps))
    p.note("100% is where every block reads the second prompt. Lines are 95% intervals.")
    only, but = (six[six.kind == k].set_index(["pair", "layer"]).share for k in ("only", "but"))
    one = f.entered(RUNS["s_enter_single"], RUNS["s_enter_single"])
    most = one[one.kind == "only"].share.max()
    p.para(f"From duck, blocks 18 to 23 are enough to get chicken's music, and from kitchen they get {only['kitchen music > chicken music', 18]:.0%} of the way. From cow they don't, and blocks 12 to 17 get furthest instead. No stretch gets far from piano towards guitar. So the word mostly comes in around the middle of the model, but "
           f"where depends on what it replaces. I also tried blocks 15 to 26 one at a time, and none got more than {most:.0%} of the way alone.")
    p.para(f"The other blocks can partly make up for those six. When only blocks 18 to 23 still read “duck music” and all the others read “chicken music”, I get {but['chicken music', 18]:.0%} of the way.")

    p.h2(both("Nouns nearest to chicken in MusicGen-large", "Noms communs les plus proches de « chicken » dans MusicGen-large"), "near")
    p.para("I didn't pick the words for this one. I took the 5,000 most common English nouns and tried six wordings for each over the same music. I wanted to see which nouns change the residual stream in much the same way as chicken.")
    chart, large = f.kinds()
    p.fig("Kinds of noun among chicken's twenty nearest, by block", "kinds")
    p.chart(**chart)
    p.note(f"Kinds are WordNet's. Of all 5,000 nouns, {large['animal']:.0%} are animals and {large['food or plant']:.0%} food or plants.")
    p.fig(both("Nouns nearest to chicken in T5 and after six of the blocks", "Noms communs les plus proches de « chicken » dans T5 et après six des blocs"), "nearest")
    p.table([both("Where", "Où"), both("Nearest first", "Du plus proche au moins proche")], f.near())
    start, end = f.larder()
    p.para(both(f"T5, the language model that reads the prompt for MusicGen-large, already puts chicken among birds and meat. Its neighbours are more mixed in MusicGen-large's first few blocks. From block {start} to block {end}, at least three quarters of its twenty nearest nouns are animals, food or plants. After that the animals thin out, and it sits with helicopters, clowns, poker and soap. My guess is that by then the "
                "model cares about what to play, and chicken is filed under things that are a bit silly.",
                f"T5, le modèle de langue qui lit le prompt pour MusicGen-large, range déjà le poulet parmi les oiseaux et la viande. Ses voisins sont plus mélangés dans les tout premiers blocs de MusicGen-large. Du bloc {start} au bloc {end}, au moins les trois quarts des vingt noms les plus proches sont des animaux, des aliments ou des plantes. Ensuite les animaux se raréfient, et il se retrouve avec les hélicoptères, les clowns, le poker et le savon. "
                "Je suppose qu'à ce stade le modèle s'occupe de ce qu'il va jouer, et que le poulet est rangé au rayon des choses un peu ridicules."))

    p.h2(both("Chicken shops and UK genres", "Chicken shops et genres britanniques"), "shops")
    p.para("I also chose some groups of my own, before looking at any of this. One was chicken shops, which in London go with grime and drill, from [Junior Spesh](https://replay.bfi.org.uk/video/47d270d9-36bf-5ae4-a45e-9723b3607aaa) to "
           "[Chicken Shop Date](https://www.dazeddigital.com/music/article/34611/1/fried-chicken-and-flirting-with-the-uks-biggest-grime-mcs). That association has also been "
           "[used against Black Londoners](https://www.dazeddigital.com/politics/article/45633/1/uk-government-launches-bizarre-anti-knife-crime-chicken-box-campaign-morleys), so I compared chicken shops with three other kinds of shop. I'm only interested here in what MusicGen-large picked up.")
    chart, _ = f.shops()
    p.fig("Nearness of four kinds of shop to five genres", "shops")
    p.chart(**chart)
    p.note("Each number is the share of 5,000 nouns that are further from the genre than the shop is, averaged over the blocks.")
    p.para("Chicken shops are fairly close to UK drill, but so are fish and chip shops, and kebab shops are closer. Coffee shops are mostly the furthest. It looks like something about takeaways, and nothing about chicken.")

    p.h2(both("Steering plain music with animals", "Pilotage de musique ordinaire avec des animaux"), "steer")
    p.para("To hear what MusicGen-large's own idea of a chicken sounds like, I added directions to the residual stream while it played “music”. Some come from a word and some from recordings of an animal, and one is random.")
    chart, _ = f.pushed()
    p.fig("Sounds the taggers hear after steering", "pushed")
    p.chart(**chart)
    p.note("Strength 1 is how far one piece of music is from the average piece. For the first three sounds a clip counts where both taggers hear it. Music is the taggers' mean probability.")
    show = [("sound", "chicken", 28, 1.0, "Recorded chicken, block 28, strength 1"), ("sound", "chicken", 28, 2.0, "Recorded chicken, block 28, strength 2"), ("sound", "crow", 20, 4.0, "Recorded crow, block 20, strength 4"),
            ("word", "chicken", 20, 2.0, "The word chicken, block 20, strength 2"), ("random", "", 20, 4.0, "A random direction, block 20, strength 4")]
    p.fig("“music” with and without steering", "pushes")
    p.table(["Direction added", "Three clips"], [["None", f.clip("grid", prompt="music")]] + [[name, f.clip("steered", kind=k, word=w, layer=b, strength=s)] for k, w, b, s, name in show])
    p.para("The direction from recorded crows gives something the taggers hear as a crow, while the one from recorded chickens gives alarm clocks and beeps. I think that makes sense because to MusicGen-large a cluck may just be a short, close, pitched blip. The direction from the word alone does very little.")

    p.h2("Chickencore", "core")
    p.para("Genres get named by putting -core on the end of something, from hardcore and metalcore to digicore and [Farmcore](https://www.shazam.com/en-gb/song/1864928449/farmcore/music-video). I couldn't find a chickencore, so I asked for one. I put -core on 36 words, some of "
           "them real genres, and also -wave, as in chillwave, to see if the ending matters.")
    p.fig("Words with -core and -wave endings", "core")
    p.table(["Word", "Plain", "-core", "Hyphen and core", "-wave"], [[w, *(f.clip("core", word=w, suffix=x, seed=0) for x in ("", "core", "-core", "wave"))] for w in ("chicken", "clown", "farm", "duck", "digi", "metal", "night", "hard")])
    p.note("The first clip for each word and ending. They all used the same random numbers.")
    p.fig("Sounds that -core and -wave add to chicken's music or take away", "cored")
    p.chart(**f.cored())
    p.note("The kinds of music whose scores change most between chicken and chickencore, with techno, heavy metal and disco.")
    p.para("Chickencore is disco. It gets drums, funk and a dance beat, loses the organ, and keeps little of what made it chicken. The score for heavy metal hardly changes. Chickenwave comes out much like chickencore, so I think MusicGen-large mostly hears that this is meant to be a modern genre. "
           "It does play metal for metalcore and trance for nightcore.")

    p.h2(both("Neurons nearest to chicken", "Neurones les plus proches de « chicken »"), "neurons")
    reads, score = scores()
    owned = table("s_neurons", "owned")
    count = owned.high + owned.low
    mine, none = int(count[owned.word == "chicken"].iloc[0]), float((count == 0).mean())
    p.para("Nick Cammarata's [Neural Networks Are Already Clean](https://already-clean.goodfire.com/essay.md) argues that single neurons mean more than they get credit for, if the whole range of each is read. So I looked for a chicken neuron among all 393,216.")
    p.para(f"I found {'no neurons' if not mine else 'one neuron' if mine == 1 else f'{mine} neurons'} with chicken among their top 25 or bottom 25 nouns in every wording. That isn't odd here, as {none:.0%} of the 5,000 nouns have none.")
    p.para("I took the 24 neurons closest to the word chicken, the 24 closest to the recordings of chickens and 24 at random. I asked a model that knew nothing of the project to describe what each neuron responds to across its whole range. I then tested each description on pairs of words and pairs of clips it hadn't seen.")
    p.fig("Blind descriptions of neurons tested on unseen pairs", "reads")
    p.table(["Neurons", "Words, own neuron", "Words, another neuron", "Clips, own neuron", "Clips, another neuron"],
            [[name, *(f"{score.loc[by, c]:.0%}" for c in ("words", "other_words", "clips", "other_clips"))] for by, name in (("word", "Closest to the word"), ("sound", "Closest to the recordings"), ("random", "At random"))],
            numeric=("Words, own neuron", "Words, another neuron", "Clips, own neuron", "Clips, another neuron"))
    p.note("How often the description picks the word or clip that activates the neuron more, for the neuron it describes and for another. Chance is 50%.")
    p.para("The neurons closest to the recordings look like one family. For clips, a description of one works about as well for another. The model calls them “fowl and dog calls”, “chicken clucking” or “theremin”. For the neurons closest to the word it mostly says “no clear pattern”, about as often as for the random "
           "ones. See [the full lists on page 3](neurons.html).")

    p.h2(both("Chicken music that people made", "Musique de poulet faite par des humains"), "people")
    p.para("Composers have been imitating hens for a few hundred years. I played MusicGen-large some of those pieces and a folk song with real chickens in it, and let it go on for ten seconds.")
    played = table("s_play", "played").set_index("name")
    about = {r["extract"].removesuffix("_extract.wav"): r for r in recordings}
    p.fig("Hen imitations and real chickens, continued by MusicGen-large", "played")
    p.table(["Recording", "Five seconds of it, then ten of the model's", "Chicken-like, inside the model"], [
        [f"[{about[n]['title'] or about[n]['what']}]({about[n]['source_page']}), {about[n]['performer']}{', ' + str(about[n]['year']) if about[n]['year'] else ''}. [{about[n]['licence'].split(' (')[0]}]({about[n]['licence_url']})",
         player(f"audio/played/{n}-0.mp3"), f"{played.place[n]:.0%}"] for n in SONGS], numeric=("Chicken-like, inside the model",))
    others = ("rameau_la_poule_meyer", "haydn_83_mvt1_heiller")
    p.note("The last column is the share of MusicGen-large's ordinary clips that score lower along the direction I got from recorded chickens. I scored two more whose licences don't let me play them here: "
           + ", ".join(f"[{about[n]['title']}]({about[n]['source_page']}) at {played.place[n]:.0%}" for n in others) + ".")
    p.para("Real chickens come out near the top. Mussorgsky's chicks and Saint-Saëns' hens are close behind. Rameau's hen is less so, and the passage I played of Haydn's, which only gets its name from one theme, is no more chicken-like than any other music.")

    p.h2(both("Stable Audio 3 Medium, a second model", "Stable Audio 3 Medium, un second modèle"), "second")
    p.para("MusicGen-large learnt from music with the vocals taken out, so it may hardly have heard a chicken. Stable Audio 3 Medium came out in May 2026. It works [differently from MusicGen-large](model.html#second), starting with noise and cleaning it up. It was also trained partly on Freesound, whose "
           "[list of recordings](https://info.stability.ai/attributions) has several hundred with a chicken word in the title or the name of whoever made them.")
    p.fig(both("Chickens heard in clips from both models", "Poules entendues dans les extraits des deux modèles"), "models")
    chart, _ = f.both_models()
    p.chart(**chart)
    p.note(both("Lines are 95% intervals.", "Les traits sont des intervalles à 95 %."))
    p.para(both("Stable Audio 3 Medium clucks and crows when asked to. It also puts chickens into music for some prompts, though “chicken music” on its own gets none here either.",
                "Stable Audio 3 Medium caquète et pousse des cocoricos quand on le lui demande. Il met aussi des poules dans la musique pour certains prompts, mais « chicken music » tout seul n'en donne aucune ici non plus."))
    p.fig(both("Clips from Stable Audio 3 Medium", "Extraits de Stable Audio 3 Medium"), "models_clips")
    p.table(["Prompt", both("First three", "Les trois premiers"), both("First three with a chicken", "Les trois premiers avec une poule")], [[f"“{q}”", f.clip("second", prompt=q), f.clip("heard", prompt=q) if ((clips.part == "heard") & (clips.prompt == q)).any() else ""]
            for q in ("chicken music", "chicken music, UK drill beat", "banjo chicken chase music", "funky chicken music", "rooster music", "chickens clucking")])
    p.note("Powered by Stability AI.")
    p.fig(both("Words with -core and -wave endings, from Stable Audio 3 Medium", "Mots terminés par -core et -wave, par Stable Audio 3 Medium"), "core_second")
    p.table([both("Word", "Mot"), both("Plain", "Seul"), "-core", both("Hyphen and core", "Trait d'union et core"), "-wave"], [[w, *(f.clip("core_second", word=w, suffix=x, seed=0) for x in ("", "core", "-core", "wave"))] for w in ("chicken", "clown", "farm", "duck", "digi", "metal", "night", "hard")])
    p.note(both("The first clip for each word and ending.", "Le premier extrait pour chaque mot et chaque terminaison."))
    p.fig("Sounds that -core and -wave add to chicken's music or take away, in Stable Audio 3 Medium", "cored_second")
    p.chart(**f.cored(second=True))
    p.note("The kinds of music whose scores change most between chicken and chickencore, with techno, disco, reggae, funny music and hip hop.")
    p.para("Here chickencore is heavy metal, chicken-core is closer to funny music and reggae, and chickenwave to hip hop and electronic music. For chicken at least, this model seems to hear what the ending is for.")
    p.para("I then tried the same test of names and sounds. I used the direction I got from each animal's or instrument's name to try to pick out recordings of it.")
    chart, _, _ = f.met(RUNS["s_second"], 23, 0.82)
    p.fig("Recordings picked out by the direction of their own name, in Stable Audio 3 Medium", "met_second")
    p.chart(**chart)
    p.note("Lines are the mean AUC over the animals and over the instruments. The bands hold 95% of the means I got by shuffling the names. This model has 24 blocks, and I took the measurements on clips that were half noise.")
    p.para(f"In the first half of Stable Audio 3 Medium the animals' names pick out their recordings too, though less well than the instruments' do. Over all the blocks, chicken's is the {'best' if second['animals']['chicken'] == 1 else nth(second['animals']['chicken']) + ' best'} of the fourteen at picking out chickens. That fits with the idea that having "
           "heard chickens, the model knows what the word is for. The two models differ in more than what they heard, though, so I can't say for sure that's why I get different results.")
    p.write(out)
