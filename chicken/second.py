"""Stable Audio 3 Medium (Stability AI, May 2026), the base model: a diffusion transformer, trained on music and on Freesound's recordings, chickens
among them. It is read as MusicGen is: what a prompt does to the same audio, and what a recording does with no text. Its input is not a run of tokens
but a whole clip, part noise, so both are read at one noise level."""

import torch
import torchaudio.functional as F
from stable_audio_3 import StableAudioModel

from chicken.model import RATE, Reading

NAME, OWN_RATE = "medium-base", 44100
STEPS, GUIDANCE = 50, 7.0  # what its documentation gives for the base model
NOISE = 0.5  # the share of noise in what it is read on
LEVELS, DRAWS = (0.3, 0.5, 0.7, 0.9), 2  # and in what it is scored on


class StableAudio:
    def __init__(self):
        self.whole = StableAudioModel.from_pretrained(NAME, device="cuda")
        self.model, self.blocks = self.whole.model, self.whole.model.model.model.transformer.layers
        self.memory = self.whole.model.model.model.transformer.num_memory_tokens

    @torch.inference_mode()
    def play(self, prompts, seed, seconds):
        """Audio (clip, sample) at RATE, one channel. Row i draws the same noise whatever the prompts."""
        x = self.whole.generate(prompt=list(prompts), duration=seconds, steps=STEPS, cfg_scale=GUIDANCE, batch_size=len(prompts), seed=seed)
        return F.resample(x.float().mean(1), OWN_RATE, RATE).cpu()

    @torch.inference_mode()
    def encode(self, audio):
        """Latents (clip, channel, frame) of audio (clip, sample) at RATE."""
        x = F.resample(torch.as_tensor(audio).cuda(), RATE, OWN_RATE)
        step = self.model.pretransform.downsampling_ratio * 2
        x = torch.nn.functional.pad(x, (0, -x.shape[-1] % step))[:, None].expand(-1, 2, -1)
        return self.model.pretransform.encode(x.to(next(self.model.pretransform.parameters()).dtype))

    @torch.inference_mode()
    def given(self, prompts, seconds):
        """What cross-attention and the rest are given for these prompts."""
        return self.model.conditioner([dict(prompt=p, seconds_total=seconds) for p in prompts], "cuda")

    def asked(self, prompts, seconds):
        """Prompts as fits() takes them, for recordings of `seconds`."""
        return self.given([*prompts, ""], seconds)

    @torch.inference_mode()
    def fits(self, audio, asked):
        """How well each prompt predicts one recording (sample) at RATE: less the mean squared error in taking noise off it, over LEVELS and DRAWS that are the same for every prompt.
        The last value is with no text."""
        z = self.encode(torch.as_tensor(audio)[None])
        inputs = self.inputs(asked, z.expand(len(asked["prompt"][0]), -1, -1))
        inputs["cross_attn_cond"] = torch.cat([inputs["cross_attn_cond"][:-1], torch.zeros_like(inputs["cross_attn_cond"][-1:])])
        n, gen, out = len(inputs["cross_attn_cond"]), torch.Generator("cuda").manual_seed(0), []
        for level in LEVELS:
            for _ in range(DRAWS):
                noise = torch.randn(z.shape, generator=gen, device="cuda").to(z)
                got = self.model.model(((1 - level) * z + level * noise).expand(n, -1, -1), torch.full((n,), level, device="cuda"), **inputs)
                out.append(-(got.float() - (noise - z).float()).square().mean((1, 2)))
        return torch.stack(out).mean(0).cpu().numpy()

    def holds(self, audio):
        """The residual stream after each block (layer, width), the mean over one recording heard with no text."""
        return self.read(self.encode(torch.as_tensor(audio)[None]), self.given([""], len(audio) / RATE), text=False).stream[0].numpy()

    def inputs(self, given, latents):
        """What the transformer is given beside the latents."""
        n, _, frames = latents.shape
        return self.model.get_conditioning_inputs({**given, "inpaint_mask": [latents.new_zeros(n, 1, frames)], "inpaint_masked_input": [torch.zeros_like(latents)]})

    @torch.inference_mode()
    def read(self, latents, given, text=True):
        """What the blocks hold over the clip's frames; with no text, cross-attention is given zeros, as in guidance's other row."""
        n, inputs = len(latents), self.inputs(given, latents)
        if not text:
            inputs["cross_attn_cond"] = torch.zeros_like(inputs["cross_attn_cond"])
        noise = torch.randn(latents.shape[1:], generator=torch.Generator("cuda").manual_seed(0), device="cuda").to(latents)
        got, cross, hooks = [], [], []
        mean = lambda x: x[:, self.memory :].float().mean(1).half()
        mlp = []
        for b in self.blocks:
            hooks += [b.register_forward_hook(lambda m, i, o: got.append(mean(o))), b.cross_attn.register_forward_hook(lambda m, i, o: cross.append(mean(o))),
                      b.ff.ff[2].register_forward_pre_hook(lambda m, i: mlp.append(mean(i[0])))]
        try:
            self.model.model((1 - NOISE) * latents + NOISE * noise, torch.full((n,), NOISE, device="cuda"), **inputs)
        finally:
            for h in hooks:
                h.remove()
        return Reading(*(torch.stack(x, 1).cpu() for x in (got, cross, mlp)))
