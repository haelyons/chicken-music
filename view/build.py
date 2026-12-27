"""The pages, built from the dataset, the clips of s_clips and s_play, and others' diagrams.

python -m view.build        writes them to view/dist; python -m http.server -d view/dist serves them
python -m view.build space  the same, then sends them to the Space
"""

import json
import os
import shutil
import sys

import soundfile

from chicken import data
from view import sources
from view.index import index
from view.model import model_page
from view.neurons import neurons_page
from view.page import OUT
from view.results import SONGS, results_page
from view.runs import RUNS, table
from view.voices import taught_voices, voices_page


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/audio/played")
    for f in table("s_clips", "clips").file:
        os.makedirs(os.path.dirname(f"{OUT}/audio/{f}"), exist_ok=True)
        shutil.copy(data.fetch(f"s_clips/{RUNS['s_clips']}/{f}"), f"{OUT}/audio/{f}")
    for name in SONGS:
        audio, rate = soundfile.read(data.fetch(f"s_play/{RUNS['s_play']}/went/{name}-0.ogg"))
        soundfile.write(f"{OUT}/audio/played/{name}-0.mp3", audio, rate, format="MP3")
    said = table("s_clips_said", "clips")
    for f in said.file:
        os.makedirs(os.path.dirname(f"{OUT}/audio/said/{f}"), exist_ok=True)
        shutil.copy(data.fetch(f"s_clips_said/{RUNS['s_clips_said']}/{f}"), f"{OUT}/audio/said/{f}")
    os.makedirs(f"{OUT}/audio/taught")
    for name in taught_voices().file:
        audio, rate = soundfile.read(data.fetch(f"s_teach/{RUNS['s_teach']}/said/{name}.ogg"))
        soundfile.write(f"{OUT}/audio/taught/{name}.mp3", audio, rate, format="MP3")
    sources.fetch(OUT)
    recordings = json.load(open(data.fetch("recordings.json")))
    model_page(OUT)
    neurons_page(OUT)
    results_page(OUT, recordings)
    voices_page(OUT)
    index(OUT)
    if sys.argv[1:] == ["space"]:
        data.publish(OUT)


if __name__ == "__main__":
    main()
