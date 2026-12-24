"""The only way to HF. Sends a run, brought here from the machine, to the dataset.

python -m chicken.data <script>/<run>
"""

import os
import sys

from huggingface_hub import HfApi

from chicken.run import OUT

DATASET = "hal2k/chicken-music-data"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token():
    rows = (line.strip().split("=", 1) for line in open(f"{ROOT}/.env") if "=" in line)
    return {k: v.strip("\"'") for k, v in rows}["HF_W_KEY_ONE"]


def upload(run):
    api = HfApi(token=token())
    api.create_repo(DATASET, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=f"{OUT}/{run}", path_in_repo=run, repo_type="dataset", repo_id=DATASET, commit_message=run)


if __name__ == "__main__":
    upload(sys.argv[1])
