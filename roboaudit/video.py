"""Decode one camera per episode into small grayscale frames for checks.

Frames are resized to 64x48 so every frame of every episode can be checked on a CPU.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import av
import numpy as np

SIZE = (64, 48)  # width, height


def decode_episodes(episodes, camera: str) -> dict[str, dict]:
    """Return {episode key: {"frames": uint8 (N,H,W), "t": float seconds (N,)}}."""
    by_file = defaultdict(list)
    for ep in episodes:
        path, start, end = ep.video[camera]
        by_file[Path(path)].append((start, end, ep.key))
    out = {key: {"frames": [], "t": []} for _, _, key in sum(by_file.values(), [])}
    for path, spans in by_file.items():
        spans.sort()
        container = av.open(str(path))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        base = float(stream.time_base)
        j = 0
        for frame in container.decode(stream):
            t = float(frame.pts * base) if frame.pts is not None else float(frame.time)
            while j < len(spans) and t >= spans[j][1] - 1e-6:
                j += 1
            if j == len(spans):
                break
            start, end, key = spans[j]
            if t + 1e-6 < start:
                continue
            out[key]["frames"].append(frame.to_ndarray(format="gray", width=SIZE[0], height=SIZE[1]))
            out[key]["t"].append(t - start)
        container.close()
    return {k: {"frames": np.stack(v["frames"]) if v["frames"] else np.zeros((0, SIZE[1], SIZE[0]), np.uint8),
                "t": np.asarray(v["t"], dtype=np.float64)} for k, v in out.items()}


def motion_energy(frames: np.ndarray) -> np.ndarray:
    """Mean absolute pixel change between consecutive frames, length N (first = second)."""
    if len(frames) < 2:
        return np.zeros(len(frames))
    diff = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))
    return np.concatenate([[diff[0]], diff])
