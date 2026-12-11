"""Load LeRobot v3 datasets into per-episode arrays.

A LeRobot v3 dataset stores joint data in Parquet files and one long video per camera.
``meta/episodes`` says which rows and which video time span belong to each episode.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


@dataclass
class Episode:
    dataset: str
    index: int
    task: str
    fps: float
    timestamp: np.ndarray            # (T,) seconds, as recorded
    frame_index: np.ndarray          # (T,)
    state: np.ndarray                # (T, D) observation.state
    action: np.ndarray | None        # (T, A)
    state_names: list[str]
    video: dict = field(default_factory=dict)   # camera -> (file, from_ts, to_ts)

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.index:04d}"

    def gripper_channels(self) -> list[int]:
        return [i for i, name in enumerate(self.state_names) if "gripper" in name.lower()]


def _names(feature) -> list[str]:
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()))
    shape = feature.get("shape", [0])[0]
    if not isinstance(names, list) or len(names) != shape:
        names = [f"dim_{i}" for i in range(shape)]
    return [str(n) for n in names]


def _tasks(root: Path) -> dict[int, str]:
    table = pq.read_table(root / "meta" / "tasks.parquet").to_pylist()
    out = {}
    for row in table:
        text = row.get("task") or row.get("__index_level_0__")
        out[int(row["task_index"])] = str(text)
    return out


def load_dataset(root: str | Path, camera: str | None = None) -> list[Episode]:
    """Return every episode of a LeRobot v3 dataset folder."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"{root}: only LeRobot v3 datasets are supported")
    name = root.name
    fps = float(info["fps"])
    state_names = _names(info["features"]["observation.state"])
    cameras = sorted(k for k, v in info["features"].items() if v["dtype"] == "video")
    tasks = _tasks(root)

    data = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path).to_pandas()
        for column in ("observation.state", "action"):
            if column in table:
                table[column] = list(np.stack(table[column].to_numpy()))
        data[path.relative_to(root).as_posix()] = table

    meta = pq.read_table(sorted((root / "meta" / "episodes").rglob("*.parquet"))[0]).to_pandas()
    for extra in sorted((root / "meta" / "episodes").rglob("*.parquet"))[1:]:
        meta = meta._append(pq.read_table(extra).to_pandas())

    episodes = []
    for _, row in meta.iterrows():
        chunk, file_ = int(row["data/chunk_index"]), int(row["data/file_index"])
        table = data[f"data/chunk-{chunk:03d}/file-{file_:03d}.parquet"]
        ep = int(row["episode_index"])
        rows = table[table["episode_index"] == ep].sort_values("index")
        task_text = row["tasks"][0] if len(row["tasks"]) else tasks.get(int(rows["task_index"].iloc[0]), "")
        video = {}
        for cam in cameras:
            c, f = int(row[f"videos/{cam}/chunk_index"]), int(row[f"videos/{cam}/file_index"])
            video[cam] = (root / "videos" / cam / f"chunk-{c:03d}" / f"file-{f:03d}.mp4",
                          float(row[f"videos/{cam}/from_timestamp"]), float(row[f"videos/{cam}/to_timestamp"]))
        episodes.append(Episode(
            dataset=name, index=ep, task=str(task_text), fps=fps,
            timestamp=rows["timestamp"].to_numpy(dtype=np.float64),
            frame_index=rows["frame_index"].to_numpy(dtype=np.int64),
            state=np.stack(rows["observation.state"].to_numpy()).astype(np.float64),
            action=np.stack(rows["action"].to_numpy()).astype(np.float64) if "action" in rows else None,
            state_names=state_names, video=video))
    episodes.sort(key=lambda e: e.index)
    return episodes


def default_camera(episodes: list[Episode]) -> str:
    """Prefer a fixed scene camera over a wrist camera."""
    cams = sorted(episodes[0].video)
    for preferred in ("cam_high", "up", "image", "cam_left", "side", "front", "top"):
        for cam in cams:
            if cam.split(".")[-1] == preferred:
                return cam
    return cams[0]
