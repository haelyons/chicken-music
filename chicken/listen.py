"""What listens to a clip in place of a person: two AudioSet taggers of different makes, a model that scores audio
against words, and measures of the signal. All take audio (clip, sample) at chicken.model.RATE."""

import multiprocessing

import librosa
import numpy as np
import torch
import torchaudio.functional as F
from panns_inference import AudioTagging
from transformers import ASTFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

from chicken.model import RATE

# larger_clap_music, as transformers has it, gives every text the same vector. Of the others this one best finds the clip a caption made.
AST, CLAP = "MIT/ast-finetuned-audioset-10-10-0.4593", "laion/larger_clap_general"
BATCH = 64
# AudioSet's own names, in both taggers' order.
CHICKEN = ("Chicken, rooster", "Cluck", "Crowing, cock-a-doodle-doo")


class Listener:
    def __init__(self):
        self.ast = ASTForAudioClassification.from_pretrained(AST).eval().cuda()
        self.ast_in = ASTFeatureExtractor.from_pretrained(AST)
        self.panns = AudioTagging(checkpoint_path=None, device="cuda")  # CNN14, which takes 32 kHz
        self.clap = ClapModel.from_pretrained(CLAP).eval().cuda()
        self.clap_in = ClapProcessor.from_pretrained(CLAP)
        self.labels = [self.ast.config.id2label[i] for i in range(len(self.ast.config.id2label))]

    @torch.inference_mode()
    def tag(self, audio):
        """Probabilities (clip, class) of AST and of PANNs."""
        a, p = [], []
        for i in range(0, len(audio), BATCH):
            x = torch.as_tensor(audio[i : i + BATCH])
            low = F.resample(x.cuda(), RATE, 16000).cpu().numpy()
            a.append(self.ast(**self.ast_in(list(low), sampling_rate=16000, return_tensors="pt").to("cuda")).logits.sigmoid().cpu().numpy())
            p.append(self.panns.inference(x.numpy())[0])
        return np.concatenate(a), np.concatenate(p)

    @torch.inference_mode()
    def embed(self, audio, words):
        """CLAP's unit vectors of the clips and of the words."""
        text = self.clap_in(text=list(words), padding=True, return_tensors="pt").to("cuda")
        out = []
        for i in range(0, len(audio), BATCH):
            high = F.resample(torch.as_tensor(audio[i : i + BATCH]).cuda(), RATE, 48000).cpu().numpy()
            x = self.clap_in(audio=list(high), sampling_rate=48000, return_tensors="pt").to("cuda")
            got = self.clap(**x, **text)
            out.append(got.audio_embeds.cpu().numpy())
        return np.concatenate(out), got.text_embeds.cpu().numpy()


def _signal(a):
    onsets = librosa.onset.onset_detect(y=a, sr=RATE, units="time")
    harmonic, percussive = librosa.effects.hpss(a)
    gaps = np.diff(onsets)
    loud = librosa.feature.rms(y=a)[0]
    return dict(
        onsets_per_s=len(onsets) / (len(a) / RATE),
        gap_spread=float(gaps.std() / gaps.mean()) if len(gaps) > 1 else np.nan,
        tempo=float(librosa.feature.tempo(y=a, sr=RATE)[0]),
        percussive=float((percussive**2).sum() / max((a**2).sum(), 1e-9)),
        centroid=float(librosa.feature.spectral_centroid(y=a, sr=RATE)[0].mean()),
        below_100hz=float((np.abs(np.fft.rfft(a))[: 100 * len(a) // RATE] ** 2).sum() / max((np.abs(np.fft.rfft(a)) ** 2).sum(), 1e-9)),
        quiet=float((loud < 0.1 * max(loud.max(), 1e-9)).mean()),
    )


def signal(audio):
    """Per clip: onsets a second, how uneven their gaps are, tempo, the share of energy that is percussive, brightness, the share
    of energy below 100 Hz, and the share of time under a tenth of the clip's loudest."""
    with multiprocessing.get_context("spawn").Pool() as pool:
        return pool.map(_signal, list(audio), chunksize=8)
