"""People, and a synthetic voice, saying one word, as recordings; and what a transcriber makes of a clip."""

import io
import os
import random
import tarfile
import wave
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torchaudio.functional as F
from huggingface_hub import hf_hub_download

from chicken.model import RATE
from chicken.recordings import Recording, _load

CORPUS, KEPT = "MLCommons/ml_spoken_words", os.path.expanduser("~/data/mswc")
PIPER = "en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx"
WHISPER = "openai/whisper-large-v3-turbo"


def _take(job):
    """Writes the clips `wanted` of one archive of the corpus to KEPT."""
    split, n, wanted = job
    wanted = {link.replace("/", "_"): link for link in wanted}  # the index has a folder to a word, the archives do not
    with tarfile.open(hf_hub_download(CORPUS, f"data/opus/en/{split}/audio/{n}.tar.gz", repo_type="dataset"), "r|gz") as t:
        for m in t:
            link = wanted.get(m.name.split("/")[-1])
            if link:
                os.makedirs(os.path.dirname(f"{KEPT}/{link}"), exist_ok=True)
                with open(f"{KEPT}/{link}", "wb") as f:
                    f.write(t.extractfile(m).read())


def spoken(words, each):
    """One-second clips of `words` cut from people reading sentences aloud (the Multilingual Spoken Words Corpus, CC BY 4.0), at most `each` of a word and one of a speaker."""
    names = ["link", "word", "valid", "speaker", "gender"]
    with tarfile.open(hf_hub_download(CORPUS, "data/splits/en/splits.tar.gz", repo_type="dataset")) as t:
        rows = pd.concat([pd.read_csv(io.BytesIO(t.extractfile(m).read()), names=names, header=0, dtype=str).assign(split=m.name.split("/")[-1][:-4]) for m in t.getmembers() if m.name.endswith(".csv")])
    rows = rows[rows.word.isin(words)].drop_duplicates(["word", "speaker"]).sample(frac=1, random_state=0).groupby("word").head(each).sort_values(["word", "link"])
    missing = {split: set(g.link) for split, g in rows[[not os.path.exists(f"{KEPT}/{x}") for x in rows.link]].groupby("split")}
    if missing:
        count = {s: int(open(hf_hub_download(CORPUS, f"data/opus/en/{s}/n_files.txt", repo_type="dataset")).read()) for s in missing}
        with ProcessPoolExecutor(12) as pool:
            list(pool.map(_take, [(s, n, missing[s]) for s in missing for n in range(count[s])]))
    return [Recording("mswc", r.link, r.speaker, r.word, _load(f"{KEPT}/{r.link}")) for r in rows.itertuples()]


def aloud(words, speakers):
    """`words` said alone by `speakers` of the 904 voices of Piper's LibriTTS-R model (MIT)."""
    from piper import PiperVoice, SynthesisConfig
    hf_hub_download("rhasspy/piper-voices", f"{PIPER}.json")
    voice = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", PIPER))
    out = []
    for w in words:
        for s in random.Random(0).sample(range(904), speakers):
            b = io.BytesIO()
            with wave.open(b, "wb") as f:
                voice.synthesize_wav(f"{w.capitalize()}.", f, syn_config=SynthesisConfig(speaker_id=s))
            b.seek(0)
            out.append(Recording("piper", f"{w}-{s}", str(s), w, _load(b)))
    return out


class Transcriber:
    def __init__(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.of, self.model = WhisperProcessor.from_pretrained(WHISPER), WhisperForConditionalGeneration.from_pretrained(WHISPER, dtype=torch.float16).eval().cuda()

    @torch.inference_mode()
    def __call__(self, audio, batch=64):
        """What is said in each clip, a list of samples at RATE."""
        out = []
        for i in range(0, len(audio), batch):
            low = [F.resample(torch.as_tensor(np.asarray(a, np.float32)), RATE, 16000).numpy() for a in audio[i : i + batch]]
            x = self.of(low, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
            out += self.of.batch_decode(self.model.generate(x, language="en", task="transcribe", max_new_tokens=40), skip_special_tokens=True)
        return [t.strip() for t in out]
