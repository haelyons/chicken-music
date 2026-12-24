"""Where a run writes, on the machine and here: ~/out/<script>/<run>/."""

import os
import sys

OUT = os.path.expanduser("~/out")


def out():
    """This script's directory for the run node.yaml named."""
    d = f"{OUT}/{os.path.splitext(os.path.basename(sys.argv[0]))[0]}/{os.environ['COMMIT']}"
    os.makedirs(d, exist_ok=True)
    return d


def at(path):
    """The directory of <script>/<run>, or of a part of one."""
    d = f"{OUT}/{path}"
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no run at {d}")
    return d


def of(script, run):
    return at(f"{script}/{run}")
