"""index.html: why ask a music model for chicken music, what it gave, the pages that show it, and a few of their clips and figures. In English, and in French
as index.fr.html, whose jokes are translated for their tone and not word by word."""

from view import figures as f
from view.page import PAGES, WRITTEN, Page, both

SHOWN = ("grid", "wordings", "nearest", "met", "models", "models_clips", "core_second", "matched", "learnt")  # the figures the index lifts from their pages, by key, in its opening's order


def index(out):
    p = Page(both("The concept of chicken in music models", "Le concept de poulet dans les modèles de musique"), 0)
    like = f.likenesses()

    p.para(both(
        "If we're anything alike you've probably thought to yourself, “what does chicken music sound like?”. Philippe Katerine has one answer in [“Poulet n° 728120”](https://vimeo.com/29097366), which follows a single chicken from the farm to his plate. I don't mean chickens the cute and delightful 2 legged non-flying avians, I mean chicken the human cultural concept represented in abstract high dimensional "
        "[residual streams](model.html#block) in transformer based music models.",
        "Si vous êtes un peu comme moi, vous vous êtes sûrement déjà demandé : « au fond, ça ressemble à quoi, de la musique de poulet ? ». Philippe Katerine a déjà une réponse, [« Poulet n° 728120 »](https://vimeo.com/29097366), qui suit un poulet bien précis de la ferme à l'assiette. Mais je ne parle ni de celui-là, ni de la poule, ce délicieux petit bipède à plumes qui a renoncé à voler. Je parle du poulet, concept culturel humain représenté dans les "
        "[flux résiduels](model.html#block) abstraits et de haute dimension de modèles de musique à base de transformers."))
    p.para(both(
        "Today we study [MusicGen-large](model.html) (trained on music with [the vocals taken out](https://github.com/facebookresearch/audiocraft/blob/main/model_cards/MUSICGEN_MODEL_CARD.md), so Katerine's lyrics would probably be lost on it) and [Stable Audio 3 Medium](model.html#second) (trained on SFX as well as music, and as far as I can tell with [the voices left in](https://arxiv.org/abs/2605.17991)). I spent ~21 GPU hours on this project and ~1 million Claude output tokens developing the methodology "
        "([probes](results.html#recorded), [steering](results.html#steer), [prompt swaps](results.html#enter), you name it).",
        "Au programme aujourd'hui : [MusicGen-large](model.html) (entraîné sur de la musique dont on a [retiré les voix](https://github.com/facebookresearch/audiocraft/blob/main/model_cards/MUSICGEN_MODEL_CARD.md), donc les paroles de Katerine lui passeraient sans doute au-dessus de la tête) et [Stable Audio 3 Medium](model.html#second) (entraîné sur des bruitages en plus de la musique et, pour autant que je sache, [sans qu'on ait retiré les voix](https://arxiv.org/abs/2605.17991)). J'ai dépensé ~21 heures de GPU sur ce projet et ~1 million de tokens de sortie de Claude pour mettre au point la méthode "
        "([sondes](results.html#recorded), [pilotage](results.html#steer), [échanges de prompts](results.html#enter), la totale)."))

    p.lead(both("[Chicken music](results.html#asked) and [the music of other words](results.html#sound)", "[La musique de poulet](results.html#asked) et [la musique d'autres mots](results.html#sound)"))
    p.para(both(
        f"As far as two taggers (models trained to name sounds) can tell, [MusicGen-large's chicken music has no chicken in it]{{birds}}. It's [a small acoustic band, plucky and old-fashioned]{{wordings}}, and of {len(like):,} words, "
        f"[the one whose music sounds most like chicken's is {like.index[0]}]{{alike}}. Through the middle of its 48 blocks, the nouns that change its residual stream most like chicken are mostly animals and food. Later on the animals thin out, and "
        "[among the nearest are helicopter, clown, poker and soap]{nearest}.",
        f"Pour autant que deux étiqueteurs (des modèles entraînés à nommer les sons) puissent en juger, [la musique de poulet de MusicGen-large ne contient pas de poulet]{{birds}}. C'est [un petit groupe acoustique à l'ancienne, plein de cordes et d'entrain]{{wordings}}, et sur {f'{len(like):,}'.replace(',', chr(0xa0))} mots, "
        f"[celui dont la musique ressemble le plus à celle de « chicken » est « {like.index[0]} »]{{alike}}. Au milieu de ses 48 blocs, les noms qui modifient son flux résiduel à la manière de « chicken » sont surtout des animaux et de la nourriture. Plus loin, les animaux se raréfient, et "
        "[parmi les plus proches on trouve hélicoptère, clown, poker et savon]{nearest}."))
    p.lead(both("[Recorded chickens](results.html#recorded), [their name](results.html#meet) and [their sound in music](results.html#steer)",
                "[Des poules enregistrées](results.html#recorded), [leur nom](results.html#meet) et [leur son en musique](results.html#steer)"))
    p.para(both(
        "The sound of a chicken is in there too. If I play MusicGen-large a real one, [it can carry on clucking]{going}. But it doesn't seem to connect that sound to the word. [It makes that connection for instruments and not for animals]{met}. When I turn up its own idea of a chicken in plain music, "
        "[I get an alarm clock]{pushed}.",
        "Le bruit de la poule s'y trouve aussi. Si j'en fais écouter une vraie à MusicGen-large, [il peut continuer à caqueter]{going}. Mais il ne semble pas relier ce bruit au mot. [Il fait ce lien pour les instruments, et pas pour les animaux]{met}. Quand je monte le son de sa propre idée de la poule dans de la musique ordinaire, "
        "[j'obtiens un réveille-matin]{pushed}."))
    p.lead(both("[Stable Audio 3 Medium](results.html#second) and [chickencore](results.html#core)", "[Stable Audio 3 Medium](results.html#second) et [le chickencore](results.html#core)"))
    p.para(both(
        "Stable Audio 3 Medium is a newer model that was trained on sound effects as well as music. [It clucks and crows when asked to]{models}, [it does connect the word to the sound]{met_second}, and [I can ask it for chicken drill]{models_clips}. "
        "In MusicGen-large [chickencore is disco]{cored}, and in Stable Audio 3 Medium [it's heavy metal]{cored_second}, which you can hear in {core_second}.",
        "Stable Audio 3 Medium est un modèle plus récent, entraîné sur des bruitages en plus de la musique. [Il caquète et pousse des cocoricos quand on le lui demande]{models}, [il fait bien le lien entre le mot et le bruit]{met_second}, et [je peux lui commander de la drill au poulet]{models_clips}. "
        "Dans MusicGen-large, [le chickencore, c'est du disco]{cored}, et dans Stable Audio 3 Medium, [c'est du heavy metal]{cored_second}, à écouter dans la {core_second}."))

    p.lead(both("[Written](voices.html#names) and [spoken names](voices.html#told) in four audio models", "[Noms écrits](voices.html#names) et [noms prononcés](voices.html#told) dans quatre modèles audio"))
    p.para(both(
        "I also wanted to know what a model has to hear to learn what a name stands for. AudioGen-medium has a decoder of the same design as MusicGen-medium's but learnt from sounds with their names, and [it picks out animals by name, which neither MusicGen does]{matched}. So it seems to come down to what a model has heard. MusicGen-large learnt from music with the vocals taken out, and yet [I can tell quite well which name a person is saying from its residual stream]{told}, though it doesn't match the voice to the written name. "
        "When I asked three of the models for a person saying “chicken” or another name, [a transcriber never heard the name]{said}, and [Stable Audio 3 Medium often gave me the animal instead]{animal}. So I taught MusicGen-medium some animals' names with voices saying them, and [it can say “chicken” now, most of the time]{learnt}. If it only ever heard an animal just after a voice said its name, [it has to say the name first to pick out the animal's sound]{bridge}, and that only works for the recordings I taught it with.",
        "Je voulais aussi savoir ce qu'un modèle doit entendre pour apprendre ce que désigne un nom. AudioGen-medium a un décodeur de même conception que celui de MusicGen-medium mais a appris à partir de bruits et de leurs noms, et [il reconnaît les animaux par leur nom, ce qu'aucun des deux MusicGen ne fait]{matched}. Cela semble donc tenir à ce qu'un modèle a entendu. MusicGen-large a appris à partir de musique dont on a retiré les voix, et pourtant [j'arrive assez bien à lire dans son flux résiduel quel nom une personne prononce]{told}, même s'il n'associe pas la voix au nom écrit. "
        "Quand j'ai demandé à trois des modèles une personne qui dit « chicken » ou un autre nom, [un transcripteur n'a jamais entendu ce nom]{said}, et [Stable Audio 3 Medium m'a souvent donné l'animal à la place]{animal}. J'ai donc fait travailler sa voix à MusicGen-medium, avec des gens qui disent des noms d'animaux, et [il sait maintenant dire « chicken », la plupart du temps]{learnt}. S'il n'a entendu un animal que juste après une voix qui dit son nom, [il doit d'abord dire le nom pour reconnaître le bruit de l'animal]{bridge}, et cela ne marche que pour les enregistrements que je lui ai appris."))

    p.lead(both("Four things a model needs for chicken music", "Quatre choses qu'il faut à un modèle pour la musique de poulet"))
    p.para(both(
        "I think a model needs four things to know chicken music. It has to know what a chicken sounds like, link the word to that sound, be able to put the sound into music, and have some idea of what people mean by chicken music. I'm not sure any of the ones I tried has all four. MusicGen-large has the sound, as [it often writes more clucking after a few seconds of a real chicken]{going}, but it doesn't link the word to it. "
        "[AudioGen-medium does, and so does Stable Audio 3 Medium, if less well]{matched}. Stable Audio 3 Medium can also [put a chicken in the music]{models}, often for “banjo chicken chase music” and never for plain “chicken music”. And MusicGen-large seems to have an idea of chicken music with no bird in it - "
        f"[a small acoustic band in all six wordings I tried]{{wordings}}, most like its music for “{like.index[0]}”. So it seems a model can have some of these without the others.",
        "Je pense qu'il faut quatre choses à un modèle pour connaître la musique de poulet. Il doit savoir quel bruit fait une poule, relier le mot à ce bruit, pouvoir mettre ce bruit en musique, et avoir une idée de ce que les gens entendent par musique de poulet. Il n'est pas certain qu'un seul de ceux que j'ai essayés ait les quatre. MusicGen-large a le bruit, car [il continue souvent à caqueter après quelques secondes d'une vraie poule]{going}, mais il n'y relie pas le mot. "
        "[AudioGen-medium le fait, et Stable Audio 3 Medium aussi, quoique moins bien]{matched}. Stable Audio 3 Medium sait également [mettre une poule dans la musique]{models}, souvent pour « banjo chicken chase music » et jamais pour « chicken music » tout court. Et MusicGen-large semble avoir de la musique de poulet une idée où il n'y a pas la moindre poule - "
        f"[un petit groupe acoustique, dans les six formulations que j'ai essayées]{{wordings}}, qui ressemble surtout à sa musique pour « {like.index[0]} ». Il semble donc qu'un modèle puisse avoir certaines de ces choses sans les autres."))
    p.para(both(
        "To link the word to the sound, I'd guess a model needs to hear the name with quite a few different recordings. When I taught MusicGen-medium some animals' names together with their sounds, [it picked out those recordings almost perfectly and new ones little better than chance]{bridge}. AudioGen-medium does well, though it may have heard some of the test recordings in training, and its text encoder and codec differ from MusicGen-medium's too. "
        "I'm less sure what teaches a model to put the chicken in the music, as I've only seen Stable Audio 3 Medium do it. And while we agree on what a chicken sounds like, I don't think we agree on what chicken music sounds like, so I can say what a model goes for but not whether it's right. I suppose it would have to hear music that people call chicken music, like “Poulet n° 728120”, and preferably with the words left in.",
        "Pour relier le mot au bruit, je suppose qu'un modèle doit entendre le nom avec pas mal d'enregistrements différents. Quand j'ai appris à MusicGen-medium des noms d'animaux en même temps que leurs bruits, [il a reconnu ces enregistrements presque parfaitement, et les nouveaux à peine mieux qu'au hasard]{bridge}. AudioGen-medium s'en sort bien, même s'il a peut-être entendu certains des enregistrements du test pendant son entraînement, et que son encodeur de texte et son codec diffèrent aussi de ceux de MusicGen-medium. "
        "Je sais moins ce qui apprend à un modèle à mettre la poule dans la musique, car je n'ai vu que Stable Audio 3 Medium le faire. Et si nous sommes d'accord sur le bruit que fait une poule, je ne crois pas que nous le soyons sur celui que fait la musique de poulet, donc je peux dire vers quoi va un modèle, mais pas s'il a raison. Je suppose qu'il lui faudrait entendre de la musique que les gens appellent musique de poulet, comme « Poulet n° 728120 », et de préférence avec les paroles."))

    p.lead(both("Safety and exploration as reasons to look inside a model", "Sécurité et exploration, deux raisons de regarder à l'intérieur d'un modèle"))
    p.para(both(
        "The broad motivation (beyond the obvious whimsy of chicken music) is to explore representations in music to understand what models are learning from input data as a function of their architecture, training parameters, etc. The high level question here is, "
        "“what kind of [model of the world](https://arxiv.org/abs/2210.13382) is this model representing given its architecture, hyperparameters, training data, learning rate, etc”. "
        "I suppose the objective is one of safety (do we know that the model is learning what we want it to learn) and of exploration (has it learnt something that we haven't).",
        "La motivation générale (au-delà du plaisir évident d'écrire « musique de poulet ») est d'explorer les représentations en musique pour comprendre ce que les modèles apprennent de leurs données d'entrée, en fonction de leur architecture, de leurs paramètres d'entraînement, etc. La question de fond est : "
        "« quel genre de [modèle du monde](https://arxiv.org/abs/2210.13382) ce modèle représente-t-il, étant donné son architecture, ses hyperparamètres, ses données d'entraînement, son taux d'apprentissage, etc. ? ». "
        "Je suppose que l'objectif relève de la sécurité (sait-on si le modèle apprend ce qu'on veut qu'il apprenne ?) et de l'exploration (a-t-il appris quelque chose que nous ignorons ?)."))
    p.para(both(
        "For safety, is this model learning basic heuristics and doing high level pattern recognition? Good outputs don't tell us. LLMs seem to do arithmetic mostly with [a bag of heuristics](https://arxiv.org/abs/2410.21272) rather than a general algorithm, "
        "and a transformer that predicted simulated planetary orbits almost perfectly [didn't follow Newton's law of gravity when fine-tuned to predict the forces](https://arxiv.org/abs/2507.06952).",
        "Côté sécurité, ce modèle apprend-il des heuristiques de base, en faisant de la reconnaissance de motifs de haut niveau ? De bonnes réponses ne nous le disent pas. Les LLM semblent faire de l'arithmétique surtout avec [un sac d'heuristiques](https://arxiv.org/abs/2410.21272) plutôt qu'avec un algorithme général, "
        "et un transformer qui prédisait presque parfaitement des orbites planétaires simulées [n'a pas suivi la loi de la gravitation de Newton une fois affiné pour prédire les forces](https://arxiv.org/abs/2507.06952)."))
    p.para(both(
        "For exploration, has it perhaps grasped some rule or abstraction that we so far have not? If LLMs are solving superhuman level problems in math, it's plausible they might have a really good representation of that math internally, and that could be useful for understanding the math. "
        "This has worked for models trained on a single game or problem - [four chess grandmasters got better at positions that show concepts taken from AlphaZero](https://arxiv.org/abs/2310.16410), and "
        "[a new algorithm for a known combinatorial map](https://arxiv.org/abs/2605.30482) was worked out from a one-layer transformer and then proved. I haven't found an example from an LLM yet.",
        "Côté exploration, a-t-il peut-être saisi une règle ou une abstraction qui nous échappe encore ? Si des LLM résolvent des problèmes de maths d'un niveau surhumain, il est plausible qu'ils aient en interne une très bonne représentation de ces maths, et elle pourrait nous aider à les comprendre. "
        "Cela a marché pour des modèles entraînés sur un seul jeu ou un seul problème - [quatre grands maîtres d'échecs ont progressé sur des positions illustrant des concepts tirés d'AlphaZero](https://arxiv.org/abs/2310.16410), et "
        "[un nouvel algorithme pour une bijection combinatoire connue](https://arxiv.org/abs/2605.30482) a été déduit d'un transformer à une couche, puis démontré. Je n'ai pas encore trouvé d'exemple venant d'un LLM."))
    p.para(both(
        "The obvious counter argument here is that prompting has shown itself to be an extremely versatile and engineerable way of interacting with these models to get highly functional outputs (like those proofs). [A benchmark on LLMs](https://arxiv.org/abs/2501.17148) "
        "found that prompting steers them better than anything else it tried, but that [differences of means](model.html#steering), which I use here, are best for detecting a concept inside the model.",
        "L'objection évidente est que le prompting s'est révélé une manière extrêmement souple et maîtrisable d'interagir avec ces modèles pour en tirer des résultats très fonctionnels (comme ces démonstrations). [Un benchmark sur des LLM](https://arxiv.org/abs/2501.17148) "
        "a montré que le prompting les pilote mieux que tout ce qu'il a essayé d'autre, mais que [les différences de moyennes](model.html#steering), que j'utilise ici, sont ce qu'il y a de mieux pour détecter un concept à l'intérieur du modèle."))
    p.para(both(
        "Back to music, both kinds of concept have been found in MusicGen - ones we have names for, like [chords and tempo](https://arxiv.org/abs/2410.00872), and [ones with no clear counterpart in music theory](https://arxiv.org/abs/2505.18186). Chicken is useful because everyone knows what one sounds like, "
        "so I can check what the model's concept leaves out. MusicGen-large doesn't seem to have one concept that covers both the word and the sound, though for instruments it may. I think that's down to what it heard, as [AudioGen-medium, which has much the same design but learnt from sounds with their names, does pick out animals by name]{matched}.",
        "Pour en revenir à la musique, les deux sortes de concepts ont été trouvées dans MusicGen - ceux qui ont déjà un nom, comme [les accords et le tempo](https://arxiv.org/abs/2410.00872), et [ceux qui n'ont pas d'équivalent clair en théorie musicale](https://arxiv.org/abs/2505.18186). Le poulet a ceci de pratique que tout le monde sait quel bruit fait une poule, "
        "et je peux donc vérifier ce qui manque au concept du modèle. MusicGen-large ne semble pas avoir un concept unique qui couvre à la fois le mot et le bruit, alors que pour les instruments, c'est possible. Je pense que cela tient à ce qu'il a entendu, car [AudioGen-medium, de conception très proche mais qui a appris à partir de bruits et de leurs noms, reconnaît bien les animaux par leur nom]{matched}."))

    p.h2(both("Site map", "Plan du site"), "site-map")
    p.table(["Page", both("Title", "Titre"), "Sections"], [[n, f"[{WRITTEN[n].title}]({file})", " | ".join(f"[{text}]({file}#{anchor})" for anchor, text in WRITTEN[n].sections)] for n, (file, _) in PAGES.items() if n in WRITTEN])
    p.h2(both("Selected clips and figures", "Choix d'extraits et de figures"), "figures")
    p.para(both("See full results on linked pages.", "Les résultats complets sont sur les pages liées, en anglais. Les prompts et les noms communs restent en anglais, la langue dans laquelle les modèles les ont lus."))
    for key in SHOWN:
        p.lift(key)
    p.write(out, french=True)
