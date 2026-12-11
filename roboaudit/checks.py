"""Label-free checks on robot demonstration episodes.

Every check uses only what a recording contains: joint states, actions, timestamps,
video frames and dataset metadata. Nothing here reads a "correct answer". Dataset-level
baselines (typical lag, typical speed, gripper range) are computed from all episodes of
the same dataset, so each episode is judged against its own robot and setup.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .video import motion_energy

SEVERITY = {"high": 3.0, "medium": 2.0, "low": 1.0}

THRESHOLDS = {
    "dt_gap_factor": 1.5,            # a step longer than 1.5 frame periods is a gap
    "frozen_seconds": 0.3,           # identical video frames or joint rows for this long
    "frozen_pixel_delta": 0.05,      # mean |pixel change| below this counts as identical
    "sync_min_dataset_corr": 0.30,   # only trust the sync check on datasets where it works
    "sync_min_episode_corr": 0.20,
    "sync_lag_seconds": 0.10,        # lag deviating this much from the dataset's own lag
    "gripper_range_fraction": 0.15,  # gripper moves less than this share of its usual range
    "spike_scale_multiple": 4.0,     # residual vs neighbours, in multiples of the dataset 99.9th percentile
    "idle_fraction": 0.5,            # robot barely moving for half the episode
    "length_robust_z": 4.0,
    "duplicate_distance_fraction": 0.05,
}


@dataclass
class Signals:
    """Per-episode arrays derived once and shared by the checks."""
    speed: np.ndarray        # joint-space speed per step (each joint scaled by its typical step)
    motion: np.ndarray       # video motion energy per frame
    frames: np.ndarray       # small grayscale frames


def _robust_scale(x: np.ndarray, axis=0) -> np.ndarray:
    mad = np.median(np.abs(x - np.median(x, axis=axis)), axis=axis)
    return np.where(mad > 0, 1.4826 * mad, np.where(np.std(x, axis=axis) > 0, np.std(x, axis=axis), 1.0))


def _zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def best_lag(motion: np.ndarray, speed: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (frames) at which video motion best matches joint speed. Positive: video lags joints."""
    n = min(len(motion), len(speed))
    motion, speed = motion[:n], speed[:n]
    best = (0, -1.0)
    for lag in range(-max_lag, max_lag + 1):
        a = motion[lag:] if lag >= 0 else motion[:lag]
        b = speed[:n - lag] if lag >= 0 else speed[-lag:]
        m = min(len(a), len(b))
        if m < 10:
            continue
        c = float(np.mean(_zscore(a[:m]) * _zscore(b[:m])))
        if c > best[1]:
            best = (lag, c)
    return best


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Length and start of the longest run of True."""
    best = (0, 0)
    run = start = 0
    for i, value in enumerate(mask):
        if value:
            if run == 0:
                start = i
            run += 1
            if run > best[0]:
                best = (run, start)
        else:
            run = 0
    return best


def spike_residual(state: np.ndarray) -> np.ndarray:
    """|sample - median of its two neighbours on each side|, per joint.

    Smooth motion (and repeated readings) leave this near zero; a sample that jumps away
    from both sides stands out.
    """
    padded = np.pad(state, ((2, 2), (0, 0)), mode="edge")
    neighbours = np.stack([padded[:-4], padded[1:-3], padded[3:-1], padded[4:]])
    return np.abs(state - np.median(neighbours, axis=0))


class DatasetBaseline:
    """Label-free reference values for one dataset, computed from all of its episodes."""

    def __init__(self, episodes, video):
        self.fps = episodes[0].fps
        states = np.concatenate([e.state for e in episodes])
        steps = np.concatenate([np.diff(e.state, axis=0) for e in episodes if len(e.state) > 1])
        self.joint_scale = _robust_scale(states)
        # Scale from steps where the joint actually changed: some datasets repeat each state
        # reading (xArm logs state at half the frame rate), and the zero steps would shrink the scale.
        self.step_scale = np.array([float(_robust_scale(c[c != 0])) if np.any(c != 0) else 1.0 for c in steps.T])
        self.step_median = np.median(steps, axis=0)
        self.repeated_state_share = float(np.mean(np.all(steps == 0, axis=1)))
        std = steps.std(axis=0)
        self.step_std = np.where(std > 0, std, 1.0)
        speeds = np.concatenate([self.speed(e) for e in episodes])
        self.speed_median = float(np.median(speeds))
        self.length_median = float(np.median([len(e.state) for e in episodes]))
        # spikes are judged per joint against this dataset's own 99.9th-percentile residual
        residuals = np.concatenate([spike_residual(e.state) for e in episodes])
        span = np.ptp(states, axis=0)
        self.spike_scale = np.maximum(np.percentile(residuals, 99.9, axis=0), 1e-6 * (span + 1))
        self.length_scale = float(_robust_scale(np.array([len(e.state) for e in episodes], float)))
        grip = episodes[0].gripper_channels()
        self.gripper_channels = grip
        self.gripper_range = {g: float(np.percentile(states[:, g], 95) - np.percentile(states[:, g], 5)) for g in grip}
        max_lag = max(2, int(round(self.fps * 0.6)))
        lags, corrs = [], []
        for e in episodes:
            v = video.get(e.key)
            if v is None or len(v["frames"]) < 10:
                continue
            lag, corr = best_lag(motion_energy(v["frames"]), self.speed(e), max_lag)
            lags.append(lag)
            corrs.append(corr)
        self.max_lag = max_lag
        self.sync_lag = float(np.median(lags)) if lags else 0.0
        self.sync_corr = float(np.median(corrs)) if corrs else 0.0
        self.sync_reliable = self.sync_corr >= THRESHOLDS["sync_min_dataset_corr"]

    def speed(self, episode) -> np.ndarray:
        if len(episode.state) < 2:
            return np.zeros(len(episode.state))
        # each joint scaled by its typical step size, so no single joint or unit dominates
        step = np.diff(episode.state, axis=0) / self.step_std
        return np.concatenate([[0.0], np.linalg.norm(step, axis=1)])


def check_episode(ep, video: dict | None, base: DatasetBaseline, evidence: dict | None = None) -> list[dict]:
    """Return the issues found in one episode.

    If ``evidence`` is a dict, it is filled with each check's strength relative to its own
    threshold (1.0 = exactly at the threshold). Used only to order episodes below the flags.
    """
    issues = []
    ev = evidence if evidence is not None else {}

    def flag(code, severity, detail, **evidence):
        issues.append(dict(code=code, severity=severity, detail=detail, **evidence))

    fps, rows = ep.fps, len(ep.state)
    frames = video["frames"] if video else np.zeros((0, 1, 1), np.uint8)
    period = 1.0 / fps

    # 1. Video present and the same length as the joint data
    if len(frames) == 0:
        flag("video_missing", "high", "No video frames found for this episode's recorded time span.",
             rows=rows)
    elif abs(len(frames) - rows) > max(1, int(0.02 * rows)):
        flag("frame_count_mismatch", "medium", "Video and joint data have different lengths.",
             rows=rows, video_frames=int(len(frames)))

    # 2. Timestamps: monotonic, no gaps, consistent with frame_index
    dt = np.diff(ep.timestamp)
    if len(dt):
        if np.any(dt <= 0):
            flag("timestamp_not_increasing", "high", "Timestamps go backwards or repeat.",
                 count=int(np.sum(dt <= 0)))
        gaps = dt > THRESHOLDS["dt_gap_factor"] * period
        ev["dropped_frames"] = float(dt.max() / (THRESHOLDS["dt_gap_factor"] * period))
        if gaps.any():
            missing = int(np.round(dt[gaps] / period).sum() - gaps.sum())
            flag("dropped_frames", "high", "Gaps in time: frames were dropped during recording.",
                 gaps=int(gaps.sum()), missing_frames=missing, largest_gap_s=round(float(dt.max()), 4))
    index_steps = np.diff(ep.frame_index)
    if len(index_steps) and np.any(index_steps != 1):
        flag("frame_index_jump", "medium", "frame_index skips or repeats.",
             count=int(np.sum(index_steps != 1)))

    speed = base.speed(ep)
    moving = speed > 0.5 * base.speed_median
    motion = motion_energy(frames) if len(frames) else np.zeros(0)

    # 3. Frozen video while the robot moves
    if len(motion) > 1:
        n = min(len(motion), len(moving))
        frozen = (motion[:n] < THRESHOLDS["frozen_pixel_delta"])
        run, start = _longest_run(frozen)
        ev["frozen_video"] = run / (THRESHOLDS["frozen_seconds"] * fps) * float(moving[start:start + run].mean() > 0.5 if run else 0)
        if run >= THRESHOLDS["frozen_seconds"] * fps and moving[start:start + run].mean() > 0.5:
            flag("frozen_video", "high", "The camera image stops changing while the joints keep moving.",
                 frames=run, start_s=round(start * period, 3))

    # 4. Frozen joint data while the picture keeps changing
    if rows > 1:
        same = np.r_[False, np.all(np.diff(ep.state, axis=0) == 0, axis=1)]
        run, start = _longest_run(same)
        active_video = (len(motion) >= start + run and run > 0 and
                        np.median(motion[start:start + run]) > 2 * max(np.median(motion), 1e-9))
        ev["frozen_state"] = run / (THRESHOLDS["frozen_seconds"] * fps) * float(active_video or len(motion) == 0)
        if run >= THRESHOLDS["frozen_seconds"] * fps and (active_video or len(motion) == 0):
            flag("frozen_state", "high", "Joint readings repeat exactly while the scene keeps changing.",
                 frames=run, start_s=round(start * period, 3))

    # 5. Camera-to-joint synchronisation, against this dataset's own typical lag
    if base.sync_reliable and len(motion) >= 10:
        lag, corr = best_lag(motion, speed, base.max_lag)
        offset = lag - base.sync_lag
        limit = max(2, THRESHOLDS["sync_lag_seconds"] * fps)
        ev["camera_joint_desync"] = abs(offset) / (limit + 1) * float(corr >= THRESHOLDS["sync_min_episode_corr"])
        if corr >= THRESHOLDS["sync_min_episode_corr"] and abs(offset) > max(2, THRESHOLDS["sync_lag_seconds"] * fps):
            flag("camera_joint_desync", "high",
                 "Video motion and joint movement are out of step compared with the rest of this dataset.",
                 lag_frames=int(lag), dataset_lag_frames=base.sync_lag, offset_s=round(offset * period, 3),
                 correlation=round(corr, 3))

    # 6. Gripper never moves (only for robots that report a gripper channel)
    for g in base.gripper_channels:
        usual = base.gripper_range[g]
        span = float(ep.state[:, g].max() - ep.state[:, g].min())
        if usual > 0:
            ev["gripper_static"] = max(ev.get("gripper_static", 0.0),
                                       THRESHOLDS["gripper_range_fraction"] * usual / max(span, 1e-9))
        if usual > 0 and span < THRESHOLDS["gripper_range_fraction"] * usual:
            flag("gripper_static", "medium", f"Gripper '{ep.state_names[g]}' barely moves in this episode.",
                 channel=ep.state_names[g], span=round(span, 4), usual_range=round(usual, 4))

    # 7. Single-sample spikes: one reading jumps away from its neighbours (sensor glitch or bad sample).
    if rows > 4:
        ratio = spike_residual(ep.state) / base.spike_scale
        t, worst = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        strength = float(ratio[t, worst])
        ev["joint_spike"] = strength / THRESHOLDS["spike_scale_multiple"]
        if strength >= THRESHOLDS["spike_scale_multiple"]:
            flag("joint_spike", "medium", f"Joint '{ep.state_names[worst]}' has one reading far from its neighbours.",
                 channel=ep.state_names[worst], times_dataset_p999=round(strength, 1), at_s=round(t * period, 3))

    # 8. Mostly idle
    if rows > 10 and base.speed_median > 0:
        idle = float(np.mean(speed < 0.05 * base.speed_median))
        ev["mostly_idle"] = idle / THRESHOLDS["idle_fraction"]
        if idle >= THRESHOLDS["idle_fraction"]:
            flag("mostly_idle", "low", "The robot barely moves for most of the episode.", idle_fraction=round(idle, 3))

    # 9. Unusual length for this dataset
    z_len = (rows - base.length_median) / max(base.length_scale, 1.0)
    ev["length_outlier"] = abs(z_len) / THRESHOLDS["length_robust_z"]
    if abs(z_len) >= THRESHOLDS["length_robust_z"]:
        flag("length_outlier", "low", "Much longer or shorter than this dataset's other episodes.",
             rows=rows, dataset_median=base.length_median, robust_z=round(float(z_len), 1))
    return issues


def trajectory_signature(ep, base: DatasetBaseline, points: int = 50) -> np.ndarray:
    """Resampled, scale-normalised joint trajectory for near-duplicate search."""
    x = (ep.state - np.median(ep.state, axis=0)) / base.joint_scale
    t = np.linspace(0, len(x) - 1, points)
    return np.stack([np.interp(t, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], axis=1).ravel()


def duplicate_pairs(episodes, base: DatasetBaseline) -> list[tuple[str, str, float]]:
    """Episode pairs whose trajectories are nearly identical (copied or re-saved demos)."""
    if len(episodes) < 3:
        return []
    sigs = np.stack([trajectory_signature(e, base) for e in episodes])
    d = np.sqrt(((sigs[:, None, :] - sigs[None, :, :]) ** 2).mean(axis=2))
    iu = np.triu_indices(len(episodes), 1)
    typical = float(np.median(d[iu]))
    out = []
    for i, j in zip(*iu):
        if d[i, j] <= THRESHOLDS["duplicate_distance_fraction"] * typical:
            out.append((episodes[i].key, episodes[j].key, float(d[i, j] / typical)))
    return out


def score(issues: list[dict], evidence: dict | None = None) -> float:
    """Severity of the flags, plus up to 0.99 for the strongest near-miss so it never outranks a flag."""
    soft = max([min(v, 0.99) for v in (evidence or {}).values()] + [0.0])
    return float(sum(SEVERITY[i["severity"]] for i in issues)) + round(soft, 4)


def tie_break(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
