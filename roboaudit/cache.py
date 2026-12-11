"""Decode once and cache episode arrays plus small video frames under work/."""
from __future__ import annotations

import pickle
from pathlib import Path

from .dataset import default_camera, load_dataset
from .video import decode_episodes

WORK = Path(__file__).resolve().parents[1] / "work"


def load_cached(root: str | Path, camera: str | None = None):
    root = Path(root)
    WORK.mkdir(exist_ok=True)
    path = WORK / f"{root.name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    episodes = load_dataset(root)
    camera = camera or default_camera(episodes)
    video = decode_episodes(episodes, camera)
    bundle = {"episodes": episodes, "camera": camera, "video": video}
    path.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    return bundle
