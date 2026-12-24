"""Recordings of chickens and of other animals, as audio at chicken.model.RATE. None of it leaves the machine, but for CC0 clips."""

import io
import os
import subprocess
from dataclasses import dataclass

import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile
from huggingface_hub import hf_hub_download, snapshot_download

from chicken.model import RATE

ESC50 = os.path.expanduser("~/data/ESC-50")


@dataclass
class Recording:
    source: str
    id: str
    origin: str  # the original recording, which several clips can come from
    label: str
    audio: np.ndarray


def _load(file):
    a, rate = soundfile.read(file, dtype="float32", always_2d=True)
    return librosa.resample(a.mean(1), orig_sr=rate, target_sr=RATE) if rate != RATE else a.mean(1)


def esc50(labels):
    if not os.path.isdir(ESC50):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/karolpiczak/ESC-50", ESC50], check=True)
    meta = pd.read_csv(f"{ESC50}/meta/esc50.csv", dtype=str)
    return [Recording("esc50", r.filename[:-4], r.src_file, r.category, _load(f"{ESC50}/audio/{r.filename}"))
            for r in meta[meta.category.isin(labels)].itertuples()]


def fsd50k(label):
    out = []
    for split in ("dev", "eval"):
        meta = pd.read_csv(hf_hub_download("Fhrozen/FSD50k", f"labels/{split}.csv", repo_type="dataset"), dtype=str)
        for r in meta[meta.labels.str.split(",").map(lambda x: label in x)].itertuples():
            out.append(Recording("fsd50k", r.fname, r.fname, label, _load(hf_hub_download("Fhrozen/FSD50k", f"clips/{split}/{r.fname}.wav", repo_type="dataset"))))
    return out


def audioset(labels, without=("Music", "Speech")):
    """Clips of AudioSet's balanced and evaluation sets with one of `labels` and no other of them, nor any of `without`."""
    d = snapshot_download("agkphysics/AudioSet", repo_type="dataset", allow_patterns=["data/bal_train/*", "data/eval/*"])
    out = []
    for split in ("bal_train", "eval"):
        for f in sorted(os.listdir(f"{d}/data/{split}")):
            table = pq.ParquetFile(f"{d}/data/{split}/{f}")
            for batch in table.iter_batches(256, columns=["video_id", "audio", "human_labels"]):
                for r in batch.to_pylist():
                    has = set(r["human_labels"])
                    kinds = has & set(labels)
                    if len(kinds) == 1 and not has & set(without):
                        out.append(Recording("audioset", r["video_id"], r["video_id"], kinds.pop(), _load(io.BytesIO(r["audio"]["bytes"]))))
    return out


def loudest(audio, seconds):
    """The `seconds` of a recording with the most energy, or all of a shorter one."""
    n = int(seconds * RATE)
    if len(audio) <= n:
        return audio
    energy = np.concatenate([[0], np.cumsum(audio.astype(np.float64) ** 2)])
    start = int(np.argmax(energy[n:] - energy[:-n]))
    return audio[start : start + n]


def level(audio):
    """RMS over the 50 ms frames within 40 dB of the loudest, so that silence around a call does not count."""
    n = RATE // 20
    a = np.pad(audio, (0, -len(audio) % n)).reshape(-1, n)
    rms = np.sqrt((a**2).mean(1))
    return float(np.sqrt((rms[rms > rms.max() / 100] ** 2).mean()))


def alone(call, seconds=10):
    """A call in the middle of silence, at an RMS of 0.1."""
    out = np.zeros(seconds * RATE, np.float32)
    at = (len(out) - len(call)) // 2
    out[at : at + len(call)] = call * (0.1 / level(call))
    return out / max(1.0, np.abs(out).max())


def mix(call, music, db):
    """Music with a call in its middle, `db` louder than the music."""
    out, at = music.copy(), (len(music) - len(call)) // 2
    out[at : at + len(call)] += call * (level(music) / level(call) * 10 ** (db / 20))
    return out / max(1.0, np.abs(out).max())
