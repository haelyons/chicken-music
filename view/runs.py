"""The runs the pages are built from, and their tables as the dataset holds them."""

import json

import numpy as np
import pandas as pd

from chicken import data

RUNS = dict(
    s_generate="20261224-d613c9e", s_calibrate="20261224-7180402", s_listen="20261224-24225ed", s_continue="20261224-bd721df", s_nouns="20261224-bd721df", s_listen_nouns="20261224-0067e5c",
    s_sweep="20261224-bd721df", s_neighbours="20261224-43f6d52", s_meet="20261224-f388c0b", s_probe="20261224-8bbdf98", s_hear="20261224-f388c0b", s_steer="20261224-f388c0b", s_listen_steer="20261224-f388c0b", s_play="20261224-efb0364", s_clips="20261224-084d434", s_core="20261224-fc5ed4c", s_core_second="20261224-c6a513d", s_second="20261224-9d3a31e",
    s_enter="20261224-0aca82c", s_enter_more="20261224-f04a7b6", s_enter_single="20261224-46893f8", s_neurons="20261224-f388c0b", s_read="20261224-a562842",
    s_match="20261226-057b461", s_say="20261226-9132ba5", s_clips_said="20261227-60db855", s_teach="20261227-b7d9f90", s_teach_asked="20261227-b7274dd", s_tell="20261227-3c139a0",
)


def table(script, file, run=None):
    return pd.read_parquet(data.fetch(f"{script}/{run or RUNS[script]}/{file}.parquet"))


def array(script, file, run=None):
    return np.load(data.fetch(f"{script}/{run or RUNS[script]}/{file}.npy"))


def listing(script, file, run=None):
    return json.load(open(data.fetch(f"{script}/{run or RUNS[script]}/{file}.json")))
