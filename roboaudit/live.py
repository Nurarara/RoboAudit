"""Live mode: check a demonstration while it is being recorded.

Feed one step at a time (timestamp, joint state, small grayscale frame). The auditor raises
an alert as soon as a problem is visible, so a data collector can re-record on the spot
instead of finding out weeks later. It uses the same thresholds as the offline checks, with
running estimates in place of dataset-wide baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .checks import THRESHOLDS


@dataclass
class Alert:
    t: float
    code: str
    detail: str


@dataclass
class LiveAuditor:
    fps: float
    step_scale: np.ndarray | None = None      # typical |step| per joint, from earlier sessions
    spike_scale: np.ndarray | None = None     # 99.9th-percentile neighbour residual per joint, from earlier sessions
    alerts: list = field(default_factory=list)
    _last_t: float | None = None
    _last_state: np.ndarray | None = None
    _last_frame: np.ndarray | None = None
    _same_frames: int = 0
    _same_state: int = 0
    _moving_frames: int = 0
    _recent: list = field(default_factory=list)
    _raised: set = field(default_factory=set)

    def _alert(self, t, code, detail, once=True):
        if once and code in self._raised:
            return
        self._raised.add(code)
        self.alerts.append(Alert(round(t, 3), code, detail))

    def update(self, t: float, state: np.ndarray, frame: np.ndarray | None = None) -> list[Alert]:
        before = len(self.alerts)
        period = 1.0 / self.fps
        need = int(np.ceil(THRESHOLDS["frozen_seconds"] * self.fps))
        if self._last_t is not None:
            dt = t - self._last_t
            if dt <= 0:
                self._alert(t, "timestamp_not_increasing", "Timestamp went backwards or repeated.")
            elif dt > THRESHOLDS["dt_gap_factor"] * period:
                self._alert(t, "dropped_frames", f"Gap of {dt:.3f} s: about {round(dt / period) - 1} frames dropped.",
                            once=False)
        if self._last_state is not None:
            step = state - self._last_state
            scale = self.step_scale if self.step_scale is not None else np.maximum(np.abs(step), 1e-9)
            moving = np.linalg.norm(step / scale) > 0.5
            self._moving_frames = self._moving_frames + 1 if moving else 0
            self._same_state = self._same_state + 1 if np.all(step == 0) else 0
        # spike check on the sample two steps back, once both of its neighbours on each side exist
        self._recent = (self._recent + [(t, state.copy())])[-5:]
        if self.spike_scale is not None and len(self._recent) == 5:
            window = np.stack([s for _, s in self._recent])
            middle = window[2]
            resid = np.abs(middle - np.median(window[[0, 1, 3, 4]], axis=0)) / self.spike_scale
            j = int(np.argmax(resid))
            if resid[j] >= THRESHOLDS["spike_scale_multiple"]:
                self._alert(self._recent[2][0], "joint_spike", f"Joint {j} had one reading far from its neighbours.",
                            once=False)
        if frame is not None and self._last_frame is not None:
            delta = float(np.abs(frame.astype(np.int16) - self._last_frame.astype(np.int16)).mean())
            self._same_frames = self._same_frames + 1 if delta < THRESHOLDS["frozen_pixel_delta"] else 0
            if self._same_frames >= need and self._moving_frames > 0:
                self._alert(t, "frozen_video", "Camera image has stopped changing while the arm moves.")
            if self._same_state >= need and delta > 1.0:
                self._alert(t, "frozen_state", "Joint readings have stopped updating while the scene changes.")
        self._last_t, self._last_state = t, state.copy()
        if frame is not None:
            self._last_frame = frame
        return self.alerts[before:]
