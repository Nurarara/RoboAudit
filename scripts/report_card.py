"""Collection report card, coverage map and live-mode replay.

Report card: per dataset (the public datasets do not record who collected each demo, so a
dataset stands in for a collector or collection session). Coverage: how evenly episodes
cover the robot's working space, and which regions are thin, as a "record more here" list.
Live replay: feed real episodes step by step and report when the live auditor raises alerts.
"""
import json
from pathlib import Path

import numpy as np

from roboaudit.checks import DatasetBaseline
from roboaudit.data import load_all
from roboaudit.live import LiveAuditor

ROOT = Path(__file__).resolve().parents[1]
GRID = 12


def coverage(episodes):
    """2D principal-component map of joint states: occupied cells, thin cells, per-episode spread."""
    states = np.concatenate([e.state for e in episodes])
    mu, sd = states.mean(0), states.std(0)
    sd[sd == 0] = 1
    z = (states - mu) / sd
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    pc = z @ vt[:2].T
    lo, hi = np.percentile(pc, 1, axis=0), np.percentile(pc, 99, axis=0)
    cells = np.clip(((pc - lo) / (hi - lo + 1e-12) * GRID).astype(int), 0, GRID - 1)
    counts = np.zeros((GRID, GRID), int)
    np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    episodes_per_cell = np.zeros((GRID, GRID), int)
    start = 0
    for e in episodes:
        c = cells[start:start + len(e.state)]
        start += len(e.state)
        for y, x in {(int(b), int(a)) for a, b in c}:
            episodes_per_cell[y, x] += 1
    occupied = episodes_per_cell > 0
    thin = occupied & (episodes_per_cell <= max(1, int(0.05 * len(episodes))))
    explained = float((vt[:2] @ np.cov(z.T) @ vt[:2].T).trace() / np.cov(z.T).trace())
    return dict(grid=GRID, explained_variance_2pc=round(explained, 3),
                occupied_cells=int(occupied.sum()), thin_cells=int(thin.sum()),
                episodes_per_cell=episodes_per_cell.tolist(),
                thin_share_of_occupied=round(float(thin.sum() / max(occupied.sum(), 1)), 3))


def report_card(name, episodes, rows):
    mine = [r for r in rows if r["dataset"] == name]
    flagged = [r for r in mine if r["issues"]]
    lengths = np.array([len(e.state) / e.fps for e in episodes])
    codes = {}
    for r in flagged:
        for c in r["codes"]:
            codes[c] = codes.get(c, 0) + 1
    clean = 1 - len(flagged) / max(len(mine), 1)
    grade = "A" if clean >= 0.98 else "B" if clean >= 0.95 else "C" if clean >= 0.9 else "D"
    states = np.concatenate([e.state for e in episodes])
    steps = np.concatenate([np.diff(e.state, axis=0) for e in episodes])
    names = episodes[0].state_names
    quirks = []
    repeated = float(np.mean(np.all(steps == 0, axis=1)))
    if repeated > 0.2:
        quirks.append(f"{repeated:.0%} of steps repeat the previous state exactly (state logged slower than video, or the robot is idle).")
    for j, nm in enumerate(names):
        wraps = sum(bool(np.any(np.abs(np.diff(e.state[:, j])) > 5.5)) for e in episodes)
        if wraps and np.ptp(states[:, j]) > 6 and np.abs(states[:, j]).max() <= 3.3:  # radians only
            quirks.append(f"'{nm}' wraps between +pi and -pi in {wraps}/{len(episodes)} episodes: unwrap before computing velocities.")
    return dict(dataset=name, quirks=quirks, episodes=len(mine), flagged=len(flagged), clean_share=round(clean, 3), grade=grade,
                issues=codes, median_seconds=round(float(np.median(lengths)), 2),
                tasks=sorted({e.task for e in episodes}))


def live_replay(bundle, key, corrupt=None):
    eps = {e.key: e for e in bundle["episodes"]}
    ep, vid = eps[key], bundle["video"][key]
    base = DatasetBaseline(bundle["episodes"], bundle["video"])
    auditor = LiveAuditor(fps=ep.fps, step_scale=base.step_std, spike_scale=base.spike_scale)
    ts, states, frames = ep.timestamp.copy(), ep.state.copy(), vid["frames"]
    if corrupt == "dropped_frames":
        keep = np.r_[0:len(ts) // 2, len(ts) // 2 + 6:len(ts)]
        ts, states, frames = ts[keep], states[keep], frames[keep[keep < len(frames)]]
    if corrupt == "joint_spike":
        i = int(3 * ep.fps)
        states[i, 0] += 0.5 * (np.percentile(states[:, 0], 95) - np.percentile(states[:, 0], 5))
    for i in range(len(ts)):
        auditor.update(float(ts[i]), states[i], frames[i] if i < len(frames) else None)
    return [a.__dict__ for a in auditor.alerts]


def main():
    bundles = load_all()
    rows = json.loads((ROOT / "results" / "audit.json").read_text(encoding="utf-8"))["episodes"]
    out = {"report_cards": [], "coverage": {}, "live": {}}
    for name, b in bundles.items():
        out["report_cards"].append(report_card(name, b["episodes"], rows))
        out["coverage"][name] = coverage(b["episodes"])
    h1 = bundles["unitreeh1_fold_clothes"]
    out["live"]["unitreeh1_fold_clothes/0032 (real camera freeze, offline check: 1.58 s)"] = live_replay(
        h1, "unitreeh1_fold_clothes/0032")
    so = bundles["svla_so101_pickplace"]
    out["live"]["svla_so101_pickplace/0000 with 6 frames removed at the midpoint"] = live_replay(
        so, "svla_so101_pickplace/0000", corrupt="dropped_frames")
    out["live"]["svla_so101_pickplace/0000 with one joint reading pushed off at 3 s"] = live_replay(
        so, "svla_so101_pickplace/0000", corrupt="joint_spike")
    out["live"]["svla_so101_pickplace/0000 unmodified"] = live_replay(so, "svla_so101_pickplace/0000")
    (ROOT / "results" / "report_card.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for card in out["report_cards"]:
        cov = out["coverage"][card["dataset"]]
        print(card["dataset"], card["grade"], f'{card["flagged"]}/{card["episodes"]} flagged', card["issues"],
              "| coverage cells", cov["occupied_cells"], "thin", cov["thin_cells"], card["quirks"])
    for k, v in out["live"].items():
        print("LIVE", k, v)


if __name__ == "__main__":
    main()
