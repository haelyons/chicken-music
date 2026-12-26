"""model.html: how MusicGen-large turns a prompt into sound, and where this project reads and edits it, in others' diagrams."""

from view.page import Page, both
from view.sources import DIAGRAMS as D


def model_page(out):
    p = Page(both("How MusicGen-large works, and where it is read", "Comment marche MusicGen-large, et où on le lit"), 2)
    p.nav()
    p.para("MusicGen-large (Meta, 2023) writes music from a sentence. It has three parts: a text encoder, a decoder that writes audio tokens, and a codec that turns the tokens into sound. "
           "The diagrams are from other people's papers and pages. The notes under them say what differs in MusicGen-large.")
    p.contents()
    p.h2(both("Prompt, text encoder and decoder", "Prompt, encodeur de texte et décodeur"), "text")
    p.para("The prompt goes through T5, a language model trained on text alone. T5 is frozen: MusicGen's training never changed it, so it has no idea what anything sounds like. "
           "Whatever the word chicken means as sound has to be in the decoder.")
    p.fig("From a prompt to music", "path")
    p.diagram(D["path"])
    p.note("The codec is left out of this diagram. “Chicken” is one token to T5.")
    p.h2(both("Audio tokens and the codec", "Tokens audio et codec"), "codec")
    p.para("The decoder does not write sound. It writes numbers from four lists of 2,048 codes, 50 times a second, and the codec EnCodec turns them into audio. The first list gives a "
           "rough version of the sound. Each list after it codes what the ones before left over.")
    p.fig("Residual quantisation", "quantise")
    p.diagram(D["quantise"])
    p.note("Drawn for a speech model with eight quantisers at 48 steps a second. MusicGen has four, at 50. The green outline belongs to that paper's own method.")
    p.para("The codec also works backwards, so a recording of a real chicken can be turned into tokens and played to the decoder.")
    p.fig("Delay between the four codebooks", "delay")
    p.diagram(D["delay"])
    p.note("MusicGen uses the pattern on the right.")
    p.para("At each step the decoder writes one code of each list. The second list runs one step behind the first, the third two behind, and the fourth three behind.")
    p.h2(both("One of the decoder's 48 blocks", "Un des 48 blocs du décodeur"), "block")
    p.para("The decoder is 48 blocks in a row. Each holds the music so far as a list of 2,048 numbers for every step. That list is the residual stream, the line that runs past the boxes. "
           "Each part of a block reads the stream and adds something to it. Self-attention looks back over the music so far. Cross-attention is the only place the words of the prompt come in. "
           "The feed-forward network, or MLP, works on one step at a time.")
    p.fig("A decoder block", "block")
    p.diagram(D["block"])
    p.note("The encoder's states are T5's. “Nx” is 48, and “Linear” is four sets of scores over 2,048 codes.")
    p.para("With no prompt, cross-attention adds nothing at all. MusicGen runs twice at every step, with the prompt and without, and exaggerates the difference between the two by three.")
    p.h2(both("Neurons", "Neurones"), "neurons")
    p.para("Each block's MLP has 8,192 neurons, 393,216 in all. A neuron multiplies the stream by its own weights, adds up the result and passes it through an activation function, GELU. The number that "
           "comes out says how strongly it adds its own output back to the stream.")
    p.fig("One neuron", "neuron")
    p.diagram(D["neuron"])
    p.note("A MusicGen neuron has 2,048 inputs. Its output then has weights of its own, which are not drawn.")
    p.h2(both("Directions and steering", "Directions et pilotage"), "steering")
    p.para("A direction is a difference between two averages of the stream. Here there are two for each animal. The word's is the stream under “chicken music” less the stream under other animals' music, on the same audio. "
           "The sound's is the stream while the decoder hears recorded chickens less the stream while it hears other animals, with no prompt. A direction can be added back while the model plays, which is called steering.")
    p.fig("Making a direction and adding it back", "steer")
    p.diagram(D["steer"])
    p.note("Drawn for a chat model, whose directions come from pairs of answers. Here they come from words and from recordings, and are added at every step.")
    p.h2(both("Stable Audio 3, the second model", "Stable Audio 3, le second modèle"), "second")
    p.para("Stable Audio 3 Medium (Stability AI, 2026) doesn't write music from left to right. It starts from a whole clip of noise and cleans it up over many steps, with the prompt read by cross-attention at each of its 24 blocks. It works on a compressed form of the sound, which a "
           "decoder then turns into audio. Its text encoder is T5Gemma.")
    p.fig("Making audio from noise", "diffusion")
    p.diagram(D["diffusion"])
    p.note("Stable Audio 3 is of the lower kind, and was read at the step where the clip is half noise.")
    p.write(out)
