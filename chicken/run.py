"""Where a run writes, on the machine and here: ~/out/<script>/<run>/."""

import os
import sys

OUT = os.path.expanduser("~/out")


def out():
    """This script's directory for the run node.yaml named."""
    d = f"{OUT}/{os.path.splitext(os.path.basename(sys.argv[0]))[0]}/{os.environ['COMMIT']}"
    os.makedirs(d, exist_ok=True)
    return d


def of(script, run):
    d = f"{OUT}/{script}/{run}"
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no run {run} of {script} at {d}")
    return d
