"""Unit tests on synthetic episodes: each check fires on its fault and stays quiet on clean data."""
import copy
import unittest

import numpy as np

from roboaudit.checks import DatasetBaseline, check_episode, score, spike_residual
from roboaudit.dataset import Episode
from roboaudit.live import LiveAuditor

FPS = 30.0


def make_episode(i, n=150, seed=0):
    rng = np.random.default_rng(seed + i)
    t = np.arange(n) / FPS
    phase = rng.uniform(0, 2 * np.pi)
    state = np.stack([np.sin(2 * np.pi * 0.4 * t + phase + k) * (10 + k) for k in range(5)], axis=1)
    grip = (np.sin(2 * np.pi * 0.3 * t + phase) > 0).astype(float) * 40
    state = np.c_[state, grip] + rng.normal(0, 0.02, (n, 6))
    ep = Episode("synthetic", i, "pick the cube", FPS, t.copy(), np.arange(n), state, None,
                 ["j0", "j1", "j2", "j3", "j4", "gripper"])
    # video whose motion follows joint speed, so the sync check has signal
    steps = np.diff(state, axis=0)
    speed = np.r_[0, np.linalg.norm(steps / steps.std(axis=0), axis=1)]
    # each frame changes from the last in proportion to how fast the arm moves
    scale = speed / (speed.max() or 1) * 60
    frames = np.clip(100 + rng.normal(0, 1, (n, 48, 64)) * scale[:, None, None], 0, 255).astype(np.uint8)
    return ep, {"frames": frames, "t": t.copy()}


class ChecksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = [make_episode(i) for i in range(30)]
        cls.episodes = [p[0] for p in pairs]
        cls.video = {p[0].key: p[1] for p in pairs}
        cls.base = DatasetBaseline(cls.episodes, cls.video)

    def codes(self, ep, vid):
        return {i["code"] for i in check_episode(ep, vid, self.base)}

    def test_clean_episodes_pass(self):
        flagged = [e.key for e in self.episodes if self.codes(e, self.video[e.key])]
        self.assertEqual(flagged, [])

    def test_dropped_frames(self):
        ep, vid = copy.deepcopy(self.episodes[3]), copy.deepcopy(self.video[self.episodes[3].key])
        keep = np.r_[0:60, 66:len(ep.state)]
        ep.timestamp, ep.state, ep.frame_index = ep.timestamp[keep], ep.state[keep], np.arange(len(keep))
        vid["frames"], vid["t"] = vid["frames"][keep], vid["t"][keep]
        self.assertIn("dropped_frames", self.codes(ep, vid))

    def test_frozen_video(self):
        ep, vid = self.episodes[4], copy.deepcopy(self.video[self.episodes[4].key])
        vid["frames"][40:70] = vid["frames"][40]
        self.assertIn("frozen_video", self.codes(ep, vid))

    def test_joint_spike(self):
        ep = copy.deepcopy(self.episodes[5])
        ep.state[80, 2] += 15
        self.assertIn("joint_spike", self.codes(ep, self.video[ep.key]))

    def test_camera_joint_desync(self):
        ep, vid = self.episodes[7], copy.deepcopy(self.video[self.episodes[7].key])
        shift = int(0.4 * FPS)
        vid["frames"] = np.roll(vid["frames"], -shift, axis=0)
        self.assertIn("camera_joint_desync", self.codes(ep, vid))

    def test_missing_video(self):
        ep = self.episodes[6]
        self.assertIn("video_missing", self.codes(ep, {"frames": np.zeros((0, 48, 64), np.uint8), "t": np.zeros(0)}))

    def test_score_orders_severity(self):
        self.assertGreater(score([{"severity": "high"}], {}), score([{"severity": "medium"}], {}))
        self.assertLess(score([], {"x": 5.0}), 1.0)


class SpikeResidualTest(unittest.TestCase):
    def test_repeated_readings_are_not_spikes(self):
        x = np.repeat(np.linspace(0, 1, 50), 2)[:, None]
        self.assertLess(spike_residual(x).max(), 0.05)


class LiveTest(unittest.TestCase):
    def test_live_alerts(self):
        ep, vid = make_episode(1)
        pairs = [make_episode(i) for i in range(20)]
        base = DatasetBaseline([p[0] for p in pairs], {p[0].key: p[1] for p in pairs})
        live = LiveAuditor(fps=FPS, step_scale=base.step_std, spike_scale=base.spike_scale)
        clean = [a for i in range(len(ep.state)) for a in live.update(ep.timestamp[i], ep.state[i], vid["frames"][i])]
        self.assertEqual(clean, [])
        live = LiveAuditor(fps=FPS, step_scale=base.step_std, spike_scale=base.spike_scale)
        state = ep.state.copy()
        state[50, 1] += 15
        alerts = []
        for i in range(len(state)):
            t = ep.timestamp[i] + (0.3 if i >= 100 else 0)
            alerts += live.update(t, state[i], vid["frames"][i])
        self.assertEqual({a.code for a in alerts}, {"joint_spike", "dropped_frames"})


if __name__ == "__main__":
    unittest.main()
