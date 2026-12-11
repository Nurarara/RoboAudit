"""Shared loading of the datasets and CLIP embeddings used by the scripts."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

from .cache import WORK, load_cached

DATASETS = ["svla_so101_pickplace", "utokyo_xarm_pick_and_place", "aloha_static_cups_open", "unitreeh1_fold_clothes"]
HF_IDS = {name: f"lerobot/{name}" for name in DATASETS}
DATA_ROOT = Path(os.environ.get("ROBOAUDIT_DATA", Path(__file__).resolve().parents[1] / "data"))


def load_all():
    return {name: load_cached(DATA_ROOT / name) for name in DATASETS}


def clip_embeddings(bundles, extra_texts=()):
    """Image embeddings per episode (cached) and text embeddings for every instruction."""
    from .instruction import Clip, keyframes
    path = WORK / "clip_images.pkl"
    clip = Clip()
    if path.exists():
        images = pickle.loads(path.read_bytes())
    else:
        images = {}
        for bundle in bundles.values():
            frames = keyframes(bundle["episodes"], bundle["camera"])
            for key, ims in frames.items():
                if ims:
                    images[key] = clip.images(ims)
        path.write_bytes(pickle.dumps(images))
    texts = sorted({e.task for b in bundles.values() for e in b["episodes"]} | set(extra_texts))
    return images, clip.texts(texts)
