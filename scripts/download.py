"""Download the four public LeRobot datasets used by RoboAudit (about 1.6 GB)."""
from huggingface_hub import snapshot_download

from roboaudit.data import DATA_ROOT, HF_IDS

for name, repo in HF_IDS.items():
    print(snapshot_download(repo, repo_type="dataset", local_dir=DATA_ROOT / name))
