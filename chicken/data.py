"""The only way to HF. Sends a run, brought here from the machine, to the dataset; what would be too large for it (the activations) is left on the
machine. Sends the pages to the Space.

python -m chicken.data <script>/<run> ...
"""

import os
import sys

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

from chicken.run import OUT

DATASET, SPACE = "hal2k/chicken-music-data", "hal2k/chicken-music"
CARD = "---\ntitle: chicken-music\nsdk: static\napp_file: index.html\n---\n"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token():
    rows = (line.strip().split("=", 1) for line in open(f"{ROOT}/.env") if "=" in line)
    return {k: v.strip("\"'") for k, v in rows}["HF_W_KEY_ONE"]


def upload(run):
    api = HfApi(token=token())
    api.create_repo(DATASET, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=f"{OUT}/{run}", path_in_repo=run, repo_type="dataset", repo_id=DATASET, commit_message=run, ignore_patterns=["*/audio/*", "audio/*"])


def fetch(path):
    """A file of the dataset, <script>/<run>/<file>, in the local hub cache."""
    return hf_hub_download(DATASET, path, repo_type="dataset", token=token())


def publish(pages):
    """Makes the Space, private until its author opens it, hold the files of directory `pages` and its card, and nothing else."""
    api = HfApi(token=token())
    api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    built = sorted(os.path.relpath(os.path.join(d, f), pages) for d, _, fs in os.walk(pages) for f in fs)
    gone = set(api.list_repo_files(SPACE, repo_type="space")) - set(built) - {"README.md", ".gitattributes"}
    api.create_commit(SPACE, [CommitOperationAdd("README.md", CARD.encode()), *(CommitOperationAdd(f, f"{pages}/{f}") for f in built), *(CommitOperationDelete(f) for f in gone)],
                      commit_message="the pages as view/build.py builds them", repo_type="space")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        upload(r)
