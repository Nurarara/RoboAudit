"""Planted-error evaluation on held-out episodes of the real datasets.

Protocol (fixed before running):
* Episodes are split by a SHA-256 hash of their key: half calibration, half held out.
  Thresholds are fixed in roboaudit/checks.py and were not tuned on planted errors,
  except the joint-spike check, which was revised six times; each revision was scored on
  fresh seeds and the earlier results are kept in results/evaluation_v*.json.
* In each of 5 seeded trials, 15% of held-out episodes get exactly one corruption,
  cycling through seven families. The corrupted copy replaces the original.
* The full audit runs on all episodes (baselines therefore include the corrupted copies,
  as they would in practice). Only held-out episodes are ranked and counted.
* Recovery is measured at review budgets of 5%, 10%, 15% and 25% of the held-out set,
  against uniform random review (hypergeometric expectation and 95% interval).
"""
import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from roboaudit.audit import audit
from roboaudit.data import clip_embeddings, load_all

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [9901, 9907, 9923, 9929, 9931]  # see EVALUATION.md: earlier seed sets were used before two spike-check fixes
RATE = 0.15
BUDGETS = [0.05, 0.10, 0.15, 0.25]
FAMILIES = ["camera_joint_desync", "frozen_video", "frozen_state", "dropped_frames",
            "gripper_stuck", "joint_spike", "instruction_swap"]


def held_out(key: str) -> bool:
    return int(hashlib.sha256(("split:" + key).encode()).hexdigest(), 16) % 2 == 1


def moving_start(ep, length, rng):
    """Pick a start where the robot is moving, so a freeze is visible."""
    speed = np.r_[0, np.linalg.norm(np.diff(ep.state, axis=0), axis=1)]
    window = np.convolve(speed, np.ones(length), "valid")
    candidates = np.argsort(window)[::-1][:max(1, len(window) // 4)]
    return int(rng.choice(list(candidates)))


def corrupt(family, ep, vid, rng, tasks):
    """Return (episode copy, video copy, task override or None, parameters)."""
    ep, vid = copy.deepcopy(ep), {k: v.copy() for k, v in vid.items()}
    fps, n = ep.fps, len(ep.state)
    if family == "camera_joint_desync":
        k = max(3, int(round(rng.uniform(0.25, 0.5) * fps)))
        if rng.random() < 0.5:   # video lags the joints by k frames
            vid["frames"], vid["t"] = vid["frames"][:-k], vid["t"][:-k]
            ep.state, ep.action = ep.state[k:], None if ep.action is None else ep.action[k:]
        else:                    # joints lag the video
            vid["frames"], vid["t"] = vid["frames"][k:], vid["t"][k:]
            ep.state, ep.action = ep.state[:-k], None if ep.action is None else ep.action[:-k]
        ep.timestamp, ep.frame_index = ep.timestamp[:len(ep.state)], ep.frame_index[:len(ep.state)]
        return ep, vid, None, {"shift_frames": k}
    if family == "frozen_video":
        length = int(round(rng.uniform(0.4, 1.0) * fps))
        s = moving_start(ep, length, rng)
        vid["frames"][s:s + length] = vid["frames"][s]
        return ep, vid, None, {"frames": length, "start": s}
    if family == "frozen_state":
        length = int(round(rng.uniform(0.4, 1.0) * fps))
        s = moving_start(ep, length, rng)
        ep.state[s:s + length] = ep.state[s]
        return ep, vid, None, {"frames": length, "start": s}
    if family == "dropped_frames":
        m = rng.randint(3, 10)
        s = rng.randint(n // 4, 3 * n // 4)
        keep = np.r_[0:s, s + m:n]
        ep.state, ep.timestamp, ep.frame_index = ep.state[keep], ep.timestamp[keep], ep.frame_index[keep]
        if ep.action is not None:
            ep.action = ep.action[keep]
        keepv = keep[keep < len(vid["frames"])]
        vid["frames"], vid["t"] = vid["frames"][keepv], vid["t"][keepv]
        ep.frame_index = np.arange(len(ep.state))   # a re-indexed export hides the gap in frame_index
        return ep, vid, None, {"dropped": m, "at": s}
    if family == "gripper_stuck":
        for g in ep.gripper_channels():
            ep.state[:, g] = ep.state[0, g]
        return ep, vid, None, {"channels": ep.gripper_channels()}
    if family == "joint_spike":
        j = rng.randrange(ep.state.shape[1])
        t = rng.randint(1, n - 2)
        spread = np.percentile(ep.state[:, j], 95) - np.percentile(ep.state[:, j], 5)
        ep.state[t, j] += (0.5 * spread or 1.0) * rng.choice([-1, 1])
        return ep, vid, None, {"joint": int(j), "at": t}
    if family == "instruction_swap":
        other = rng.choice([t for t in tasks if t != ep.task])
        return ep, vid, other, {"new_task": other}
    raise ValueError(family)


def random_interval(n, k, budget):
    """Hypergeometric mean and central 95% interval of failures found by random review."""
    from scipy.stats import hypergeom
    dist = hypergeom(n, k, budget)
    return budget * k / n, (int(dist.ppf(0.025)), int(dist.ppf(0.975)))


def auc(scores_pos, scores_neg):
    wins = sum((p > q) + 0.5 * (p == q) for p in scores_pos for q in scores_neg)
    return wins / (len(scores_pos) * len(scores_neg))


def main():
    clean = load_all()
    images, texts = clip_embeddings(clean)
    tasks = sorted({e.task for b in clean.values() for e in b["episodes"]})
    holdout = [e.key for b in clean.values() for e in b["episodes"] if held_out(e.key)]
    trials = []
    for seed in SEEDS:
        rng = random.Random(seed)
        n_plant = int(round(RATE * len(holdout)))
        order = sorted(holdout, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
        bundles = {name: {"episodes": list(b["episodes"]), "video": dict(b["video"]), "camera": b["camera"]}
                   for name, b in clean.items()}
        index = {e.key: (name, i) for name, b in bundles.items() for i, e in enumerate(b["episodes"])}
        planted, override, f = {}, {}, 0
        for key in order:
            if len(planted) == n_plant:
                break
            name, i = index[key]
            ep = bundles[name]["episodes"][i]
            if len(bundles[name]["video"][key]["frames"]) == 0:
                continue  # no decodable video (a real dataset bug): nothing to corrupt
            for _ in range(len(FAMILIES)):
                family = FAMILIES[f % len(FAMILIES)]
                f += 1
                if family == "gripper_stuck" and not ep.gripper_channels():
                    continue
                if family == "instruction_swap" and key not in images:
                    continue
                break
            new_ep, new_vid, task, params = corrupt(family, ep, bundles[name]["video"][key], rng, tasks)
            bundles[name]["episodes"][i] = new_ep
            bundles[name]["video"][key] = new_vid
            if task:
                override[key] = task
            planted[key] = {"family": family, **params}
        rows = [r for r in audit(bundles, images, texts, override) if r["key"] in set(holdout)]
        n, k = len(rows), len(planted)
        result = {"seed": seed, "holdout": n, "planted": k, "budgets": {}, "families": {}}
        for b in BUDGETS:
            m = int(math.floor(b * n))
            found = sum(r["key"] in planted for r in rows[:m])
            mean, (lo, hi) = random_interval(n, k, m)
            result["budgets"][f"{int(b * 100)}%"] = {"reviewed": m, "found": found, "random_mean": round(mean, 2),
                                                    "random_95": [lo, hi]}
        m15 = int(math.floor(0.15 * n))
        top = {r["key"] for r in rows[:m15]}
        flagged = {r["key"] for r in rows if r["issues"]}
        fam = defaultdict(lambda: {"planted": 0, "in_top_15%": 0, "flagged": 0})
        for key, p in planted.items():
            fam[p["family"]]["planted"] += 1
            fam[p["family"]]["in_top_15%"] += key in top
            fam[p["family"]]["flagged"] += key in flagged
        result["families"] = dict(fam)
        result["clean_flagged"] = sum(1 for r in rows if r["key"] not in planted and r["issues"])
        result["clean_flagged_keys"] = [r["key"] for r in rows if r["key"] not in planted and r["issues"]]
        result["clean"] = n - k
        result["auc"] = round(auc([r["score"] for r in rows if r["key"] in planted],
                                  [r["score"] for r in rows if r["key"] not in planted]), 3)
        trials.append(result)
        print(seed, json.dumps({b: (v["found"], v["random_mean"]) for b, v in result["budgets"].items()}),
              "auc", result["auc"], "clean flagged", result["clean_flagged"], "/", result["clean"])
    total = {"trials": trials, "protocol": __doc__.strip()}
    agg = defaultdict(lambda: [0, 0, 0.0])
    for t in trials:
        for b, v in t["budgets"].items():
            agg[b][0] += v["found"]
            agg[b][1] += t["planted"]
            agg[b][2] += v["random_mean"]
    total["pooled"] = {b: {"found": v[0], "planted": v[1], "random_mean": round(v[2], 1)} for b, v in agg.items()}
    fam_total = defaultdict(lambda: {"planted": 0, "in_top_15%": 0, "flagged": 0})
    for t in trials:
        for fname, v in t["families"].items():
            for kk in v:
                fam_total[fname][kk] += v[kk]
    total["pooled_families"] = dict(fam_total)
    total["pooled_clean_flagged"] = [sum(t["clean_flagged"] for t in trials), sum(t["clean"] for t in trials)]
    total["auc_mean"] = round(float(np.mean([t["auc"] for t in trials])), 3)
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(total, indent=1), encoding="utf-8")
    print(json.dumps({k: total[k] for k in ("pooled", "pooled_families", "pooled_clean_flagged", "auc_mean")}, indent=1))


if __name__ == "__main__":
    main()
