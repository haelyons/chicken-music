"""AudioGen-medium (Meta, 2023): MusicGen's design, trained on named sounds in place of music, animals among them, with most speech left out. Its weights
are only published in audiocraft's format, so they are put into transformers' modules here, and it is read and played as MusicGen is."""

import re

import torch
import torchaudio.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EncodecConfig, EncodecModel, MusicgenForCausalLM, T5EncoderModel
from transformers.models.musicgen.configuration_musicgen import MusicgenDecoderConfig

from chicken.model import RATE, MusicGen

NAME, T5, OWN_RATE = "facebook/audiogen-medium", "google-t5/t5-large", 16000
WIDTH = 1536
DECODER = (("transformer.", "model.decoder."), ("cross_attention", "encoder_attn"), ("linear1", "fc1"), ("linear2", "fc2"), ("norm1", "self_attn_layer_norm"), ("norm_cross", "encoder_attn_layer_norm"),
           ("norm2", "final_layer_norm"), ("out_norm", "model.decoder.layer_norm"), ("linears", "lm_heads"))


def fill(module, state, without=()):
    """Loads `state` into `module`, and raises if either has a weight the other lacks."""
    got = module.load_state_dict(state, strict=False)
    lacks = [k for k in got.missing_keys if not any(w in k for w in without)]
    if lacks or got.unexpected_keys:
        raise ValueError(f"no weights for {lacks[:5]}, no place for {got.unexpected_keys[:5]}")
    return module


def decoder(state):
    out = {}
    for k, v in state.items():
        k = re.sub(r"^emb\.", "model.decoder.embed_tokens.", k)
        for a, b in DECODER:
            k = k.replace(a, b)
        if "in_proj_weight" in k:
            out |= {k.replace("in_proj_weight", f"{p}_proj.weight"): x for p, x in zip("qkv", v.chunk(3))}
        else:
            out[k] = v
    model = MusicgenForCausalLM(MusicgenDecoderConfig(hidden_size=WIDTH, ffn_dim=4 * WIDTH, num_hidden_layers=48, num_attention_heads=24, num_codebooks=4, audio_channels=1))
    return fill(model, out, without=("embed_positions",))


def codec(state):
    model = EncodecModel(EncodecConfig(upsampling_ratios=[8, 5, 4, 2], target_bandwidths=[2.2], num_filters=64, sampling_rate=OWN_RATE, codebook_size=2048, use_causal_conv=False, normalize=False, use_conv_shortcut=False))
    new = any("parametrizations" in k for k in model.state_dict())
    out = {}
    for k, v in state.items():
        k = re.sub(r"quantizer\.vq\.layers\.(\d+)\._codebook", r"quantizer.layers.\1.codebook", re.sub(r"\.(conv|convtr)\.\1\.", ".conv.", k)).replace("coder.model.", "coder.layers.")
        if new:
            k = k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1")
        out[k] = v
    return fill(model, out)


class AudioGen(MusicGen):
    def __init__(self):
        state, sound = (torch.load(hf_hub_download(NAME, f), map_location="cpu", weights_only=True)["best_state"] for f in ("state_dict.bin", "compression_state_dict.bin"))
        before = "condition_provider.conditioners.description.output_proj."
        self.tokenizer = AutoTokenizer.from_pretrained(T5)
        self.t5 = T5EncoderModel.from_pretrained(T5, dtype=torch.float32).eval().cuda()
        self.project = fill(torch.nn.Linear(self.t5.config.d_model, WIDTH), {k.removeprefix(before): v.float() for k, v in state.items() if k.startswith(before)}).cuda()
        self.decoder = decoder({k: v for k, v in state.items() if not k.startswith(before)}).eval().half().cuda()
        self.codec = codec(sound).float().eval().cuda()
        self.layers = self.decoder.model.decoder.layers

    @torch.inference_mode()
    def decode(self, codes):
        return F.resample(super().decode(codes), OWN_RATE, RATE)

    @torch.inference_mode()
    def encode(self, audio):
        return super().encode(F.resample(audio.cuda(), RATE, OWN_RATE))
