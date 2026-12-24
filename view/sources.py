"""The work of others the pages show. No diagram is ours and none is kept in this repo: fetch() downloads each from where it was published, checks that it is
the file we looked at, crops it where only part of it is about what we show, and writes it beside the pages. Each one's licence lets it be shown here; the
credit under it names its authors, its licence and what was changed. After cassandra's (haelyons/cassandra, view/sources.py)."""

import hashlib
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import pypdfium2
from PIL import Image

CACHE = os.path.expanduser("~/.cache/chicken-music/diagrams")
BY, BY_SA, BY_SA_3 = (("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"), ("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/"),
                      ("CC BY-SA 3.0", "https://creativecommons.org/licenses/by-sa/3.0/"))


@dataclass(frozen=True)
class Diagram:
    authors: str
    year: int
    title: str
    page: str  # where it was published
    figure: str
    url: str
    sha256: str  # of the file at `url`
    licence: tuple[str, str]
    file: str
    alt: str
    width: int
    crop: tuple[float, float, float, float] | None = None  # left, top, right, bottom, as shares of the picture or of the PDF's page
    sheet: int | None = None  # the PDF's page, from 1
    inside: bool = False  # whether the PDF is in a zip

    def credit(self):
        kept = "Unchanged." if self.crop is None else "Cropped." if self.licence is BY else "Cropped, and the crop is under the same licence."
        return f"Diagram: {self.authors} ({self.year}), [{self.title}]({self.page}), {self.figure}. [{self.licence[0]}]({self.licence[1]}). {kept}"


TUTORIAL = ("Modrzejewski, Kurkowska and Herremans", 2026, "A Tutorial on Generative Models for Music Audio", "https://arxiv.org/abs/2610.38252v1")
TUTORIAL_PDF = ("https://arxiv.org/pdf/2610.38252v1", "28b798e53e3f47859940b57ceec0ec4b817f8c883da11962067aeecc0dab5a5f", BY_SA)
DIAGRAMS = dict(
    path=Diagram("Zhang et al.", 2024, "Instruct-MusicGen: Unlocking Text-to-Music Editing for Music Language Models via Instruction Tuning", "https://arxiv.org/abs/2405.18386v3", "Figure 1, left part",
                 "https://arxiv.org/html/2405.18386v3/preview_v1.png", "d8bfa604b140a942311778fbeb6b4449de7721eaba2c56e217a8a13111e41964", BY_SA, "diagram-path.png",
                 "A text prompt passes through a T5 encoder into MusicGen, which gives music", 420, (0.02, 0.03, 0.345, 0.215)),
    quantise=Diagram("Nishimura et al.", 2024, "HALL-E: Hierarchical Neural Codec Language Model for Minute-Long Zero-Shot Text-to-Speech Synthesis", "https://arxiv.org/abs/2410.04380v1", "Figure 2(a)",
                     "https://arxiv.org/pdf/2410.04380v1", "114835b74149b89ce3d6864794eb83b4c04765b98c03edaae80e19a0fcd5eef5", BY, "diagram-quantise.png",
                     "Quantisers in a chain, each coding what the ones before it left over, with all their outputs added up", 300, (0.095, 0.079, 0.262, 0.285), 4),
    delay=Diagram(*TUTORIAL, "Figure 4.2", *TUTORIAL_PDF, "diagram-delay.png", "Four rows of tokens, each starting one step after the row above", 760, (0.19, 0.18, 0.83, 0.355), 21),
    block=Diagram("Daniel Voigt Godoy", 2021, "Deep Learning Visuals", "https://github.com/dvgodoy/dl-visuals", "Transformers/dec_both.png, right half",
                  "https://raw.githubusercontent.com/dvgodoy/dl-visuals/95f792b37ff7ef0c098e06a778d2f3af8205903e/Transformers/dec_both.png",
                  "4e4a2536aaea60a67aa3e138609d796683ef4bb3f8371c88f52c29e2ccb17c61", BY, "diagram-block.png",
                  "A decoder block: self-attention, cross-attention to the text and a feed-forward network each add their output to a line that runs past them", 380, (0.5, 0, 1, 1)),
    neuron=Diagram("Chrislb", 2005, "Artificial neuron model", "https://commons.wikimedia.org/wiki/File:ArtificialNeuronModel_english.png", "Wikimedia Commons",
                   "https://upload.wikimedia.org/wikipedia/commons/6/60/ArtificialNeuronModel_english.png", "864f338cc526ea57d05e6e0af8c48e9b68a2ec2516a635a3da2c351ffb3d858d", BY_SA_3,
                   "diagram-neuron.png", "Inputs are multiplied by weights, added up and passed through an activation function to give one number", 520),
    steer=Diagram("Panickssery et al.", 2023, "Steering Llama 2 via Contrastive Activation Addition", "https://arxiv.org/abs/2312.06681v4", "Figure 1", "https://arxiv.org/pdf/2312.06681v4",
                  "1394cef5a24c0c7e5b8bea7d66ad398bae5d4d222cefe060cdc99b50bd66e798", BY, "diagram-steer.png",
                  "The mean difference between two sets of activations is a direction, and a multiple of it is added at one layer", 460, (0.51, 0.24, 0.94, 0.765), 1),
    diffusion=Diagram(*TUTORIAL, "Figure 4.1(c, d)", *TUTORIAL_PDF, "diagram-diffusion.png", "Noise is cleaned up over several steps under a condition, then decoded into audio", 760,
                      (0.17, 0.357, 0.83, 0.511), 20),
    hens=Diagram("Hillebrecht et al.", 2024, "Circadian Corticosterone Profile in Laying Hens", "https://doi.org/10.3390/ani14060873", "Supplementary Figure S1",
                 "https://pmc-oa-opendata.s3.amazonaws.com/PMC10967282.1/animals-14-00873-s001.zip", "b0306d516f70dd5588b169d23f031ea85a760223f569334b16bc18190fc8f5c4", BY, "diagram-hens.png",
                 "Spectrograms of eleven hen calls: clucks are short separate bursts, the gakel call a long run of notes", 760, (0.128, 0.12, 0.607, 0.815), 10, True),
    crow=Diagram("Wright, Westander and Jensen", 2025, "Domestication effects on crowing in chickens", "https://doi.org/10.1098/rstb.2024.0199", "Figure 1",
                 "https://pmc-oa-opendata.s3.amazonaws.com/PMC12079126.1/rstb.2024.0199.f001.jpg", "d604365f69ca62fa952f9834176cab20fbde22bd49e3fbcfbc3eada3e942406d", BY, "diagram-crow.jpg",
                 "One crow as a waveform and a spectrogram: three short syllables, then a long one of stacked bands", 620),
)


def held(d):
    """The file as published, from the local cache if it is there."""
    path = os.path.join(CACHE, d.sha256)
    if not os.path.exists(path):
        with urllib.request.urlopen(urllib.request.Request(d.url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            b = r.read()
        if hashlib.sha256(b).hexdigest() != d.sha256:
            raise ValueError(f"{d.url} is not the file {d.file} was made from")
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b)
    return open(path, "rb").read()


def fetch(out):
    """Writes every diagram to `out`."""
    for d in DIAGRAMS.values():
        b = held(d)
        if d.inside:
            z = zipfile.ZipFile(io.BytesIO(b))
            pdfs = [n for n in z.namelist() if n.endswith(".pdf")]
            if len(pdfs) != 1:
                raise ValueError(f"{d.url} holds {pdfs}")
            b = z.read(pdfs[0])
        if d.crop:
            whole = pypdfium2.PdfDocument(b)[d.sheet - 1].render(scale=300 / 72).to_pil() if d.sheet else Image.open(io.BytesIO(b)).convert("RGBA")
            w, h = whole.size
            png = io.BytesIO()
            whole.crop(tuple(round(s * n) for s, n in zip(d.crop, (w, h, w, h)))).save(png, "PNG", optimize=True)
            b = png.getvalue()
        with open(os.path.join(out, d.file), "wb") as f:
            f.write(b)
