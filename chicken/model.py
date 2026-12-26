"""MusicGen-large from its parts: text in, audio tokens in and out, and the delay between its codebooks.

transformers' own forward pass applies neither the start token nor the delay, and its generate() returns audio
without the tokens, so both are done here."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, DynamicCache, EncoderDecoderCache, MusicgenForConditionalGeneration

NAME = "facebook/musicgen-large"
RATE, FPS, BOOKS, START = 32000, 50, 4, 2048
GUIDANCE, TOP_K = 3.0, 250  # Meta's; transformers would take the top 50


@dataclass
class Text:
    states: torch.Tensor  # prompt, token, width
    mask: torch.Tensor

    def none(self):
        """The row guidance runs without the text: the model was trained on it, and its cross-attention adds nothing."""
        return Text(torch.zeros_like(self.states), torch.zeros_like(self.mask))

    def like(self, other):
        """One prompt, padded to as many tokens as `other` has."""
        n = other.states.shape[1]
        states, mask = other.states.new_zeros(1, n, other.states.shape[2]), other.mask.new_zeros(1, n)
        states[:, : self.states.shape[1]], mask[:, : self.mask.shape[1]] = self.states, self.mask
        return Text(states, mask)

    def __add__(self, other):
        return Text(torch.cat([self.states, other.states]), torch.cat([self.mask, other.mask]))

    def repeat(self, n):
        return Text(self.states.repeat_interleave(n, 0), self.mask.repeat_interleave(n, 0))


@dataclass
class Reading:
    """Means over the positions read, in 16 bits, on the CPU."""
    stream: torch.Tensor  # clip, layer, width: the residual stream after each block
    cross: torch.Tensor  # clip, layer, width: what the block's cross-attention adds to it
    mlp: torch.Tensor  # clip, layer, neuron: the block's MLP neurons after the GELU


def delay(codes):
    """Codes (clip, codebook, frame) as the decoder is fed them: a start, then codebook k behind by k."""
    b, k, t = codes.shape
    x = codes.new_full((b, k, t + k), START)
    for i in range(k):
        x[:, i, 1 + i : 1 + i + t] = codes[:, i]
    return x


class MusicGen:
    def __init__(self, name=NAME):
        # T5 and the codec stay in 32 bits; T5 overflows in 16, the decoder was trained in it.
        m = MusicgenForConditionalGeneration.from_pretrained(name, dtype=torch.float32).eval().cuda()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.t5, self.project, self.codec, self.decoder = m.text_encoder, m.enc_to_dec_proj, m.audio_encoder, m.decoder.half()
        self.layers = self.decoder.model.decoder.layers

    @torch.inference_mode()
    def text(self, prompts):
        t = self.tokenizer(list(prompts), padding=True, return_tensors="pt").to("cuda")
        h = self.project(self.t5(**t).last_hidden_state) * t.attention_mask[..., None]
        return Text(h.half(), t.attention_mask)

    def forward(self, codes, text):
        """Logits (clip, codebook, position, code) with the codes given: codebook k of frame t is predicted at t+k."""
        x = delay(codes)
        out = self.decoder(x.flatten(0, 1), encoder_hidden_states=text.states, encoder_attention_mask=text.mask, use_cache=False)
        return out.logits.view(*x.shape, -1)

    @torch.inference_mode()
    def read(self, codes, text, first=1, last=None):
        """What the decoder holds at positions `first` to `last` with these codes given; position 0 is the start token."""
        got = {"stream": [], "cross": [], "mlp": []}
        mean = lambda x: x[:, first:last].float().mean(1).half()
        hooks = []
        for block in self.layers:
            hooks += [block.register_forward_hook(lambda m, i, o: got["stream"].append(mean(o))),
                      block.encoder_attn.register_forward_hook(lambda m, i, o: got["cross"].append(mean(o[0]))),
                      block.fc2.register_forward_pre_hook(lambda m, i: got["mlp"].append(mean(i[0])))]
        try:
            self.forward(codes, text)
        finally:
            for h in hooks:
                h.remove()
        return Reading(**{k: torch.stack(v, 1).cpu() for k, v in got.items()})

    @torch.inference_mode()
    def fits(self, audio, text):
        """How well each row of `text` predicts one recording (sample) at RATE: the mean log probability of its codes. The last value is with no text."""
        codes = self.encode(torch.as_tensor(audio)[None])
        text = text + self.text([""]).none().like(text)
        n = len(text.states)
        return self.likely(codes.expand(n, -1, -1), text).mean(1).cpu().numpy()

    def likely(self, codes, text):
        """The log probability of every frame (clip, frame), the mean over its codebooks."""
        logits, frames = self.forward(codes, text), codes.shape[-1]
        return torch.stack([logits[:, k, k : k + frames].float().log_softmax(-1).gather(-1, codes[:, k, :, None])[..., 0] for k in range(BOOKS)]).mean(0)

    def play(self, prompts, seed, seconds):
        """Audio (clip, sample) at RATE. Row i draws the same noise whatever the prompts."""
        return self.decode(self.generate(self.text(prompts), seed, round(seconds * FPS))).cpu()

    def asked(self, prompts, seconds):
        """Prompts as fits() takes them, whatever the length of the recordings."""
        return self.text(prompts)

    def holds(self, audio):
        """The residual stream after each block (layer, width), the mean over one recording heard with no text."""
        return self.read(self.encode(torch.as_tensor(audio)[None]), self.text([""]).none()).stream[0].numpy()

    @torch.inference_mode()
    def generate(self, text, seed, frames, given=None, draws=None):
        """Codes (clip, codebook, frame), a clip to a row of `text`, going on from the codes `given` if there are any. The noise
        depends on the seed and the number of rows alone, or of `draws`, which the rows then take in turn, and is added to the logits
        (Gumbel's), so that two prompts part only where their predictions do."""
        heard = 0 if given is None else given.shape[-1]
        n = len(text.states)
        both = text + text.none()
        cache = EncoderDecoderCache(DynamicCache(config=self.decoder.config), DynamicCache(config=self.decoder.config))
        gen = torch.Generator("cuda").manual_seed(seed)
        x = torch.full((n, BOOKS, 1), START, device="cuda")
        for p in range(frames + BOOKS - 1):
            out = self.decoder(x[..., -1:].repeat(2, 1, 1).flatten(0, 1), encoder_hidden_states=both.states,
                               encoder_attention_mask=both.mask, cache=cache, use_cache=True)
            with_text, without = out.logits[:, -1].float().view(2, n, BOOKS, -1)
            logits = without + GUIDANCE * (with_text - without)
            logits = logits.masked_fill(logits < logits.topk(TOP_K).values[..., -1:], -torch.inf)
            noise = -torch.log(-torch.log(torch.rand((draws or n, *logits.shape[1:]), generator=gen, device="cuda")))
            new = (logits + noise.repeat(n // (draws or n), 1, 1)).argmax(-1)
            for k in range(BOOKS):
                if not 0 <= p - k < frames:
                    new[:, k] = START
                elif p - k < heard:
                    new[:, k] = given[:, k, p - k]
            x = torch.cat([x, new[..., None]], -1)
        return torch.stack([x[:, k, 1 + k : 1 + k + frames] for k in range(BOOKS)], 1)

    @contextmanager
    def pushed(self, layer, vector):
        """While it lasts, `vector` is added to the residual stream after block `layer`, at every position and in both of guidance's rows."""
        hook = self.layers[layer].register_forward_hook(lambda m, i, o: o + vector.to(o))
        try:
            yield
        finally:
            hook.remove()

    @contextmanager
    def reading(self, layers, text):
        """While it lasts, these blocks' cross-attention reads `text`, of as many tokens, in place of the text generate() was given; the row without text
        stays without."""
        def swap(m, args, kwargs):
            states = kwargs["key_value_states"].clone()
            states[: len(text.states)] = text.states
            return args, kwargs | dict(key_value_states=states)
        hooks = [self.layers[i].encoder_attn.register_forward_pre_hook(swap, with_kwargs=True) for i in layers]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    @torch.inference_mode()
    def decode(self, codes):
        """Audio (clip, sample) at RATE."""
        return self.codec.decode(codes[None], [None]).audio_values[:, 0]

    @torch.inference_mode()
    def encode(self, audio):
        """Codes of audio (clip, sample) at RATE."""
        return self.codec.encode(audio[:, None].cuda()).audio_codes[0]
