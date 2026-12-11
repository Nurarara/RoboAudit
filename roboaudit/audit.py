"""Run every check over a set of datasets and rank the episodes for review."""
from __future__ import annotations

from .checks import DatasetBaseline, check_episode, duplicate_pairs, score, tie_break
from .instruction import Z_THRESHOLD, instruction_issue, instruction_z


def audit(bundles: dict, image_emb: dict | None = None, text_emb: dict | None = None,
          task_override: dict | None = None) -> list[dict]:
    """Return one row per episode, sorted by review priority (highest risk first).

    bundles: {dataset: {"episodes", "video", "camera"}}
    image_emb/text_emb: CLIP embeddings for the instruction check (optional)
    task_override: {episode key: instruction} used by the planted-error evaluation
    """
    rows = []
    for name, bundle in bundles.items():
        episodes, video = bundle["episodes"], bundle["video"]
        base = DatasetBaseline(episodes, video)
        dups = duplicate_pairs(episodes, base)
        dup_of = {}
        for a, b, d in dups:
            dup_of.setdefault(a, []).append((b, d))
            dup_of.setdefault(b, []).append((a, d))
        for ep in episodes:
            evidence = {}
            issues = check_episode(ep, video.get(ep.key), base, evidence)
            for other, d in dup_of.get(ep.key, []):
                issues.append(dict(code="near_duplicate", severity="medium",
                                   detail="Joint trajectory is almost identical to another episode.",
                                   other=other, relative_distance=round(d, 4)))
            rows.append(dict(key=ep.key, dataset=name, episode=ep.index, task=ep.task, frames=len(ep.state),
                             seconds=round(len(ep.state) / ep.fps, 2), issues=issues,
                             sync_lag_frames=base.sync_lag, sync_reliable=base.sync_reliable,
                             evidence={k: round(float(v), 4) for k, v in evidence.items()}))
    if image_emb and text_emb:
        override = task_override or {}
        keys = [r["key"] for r in rows]
        tasks = [override.get(r["key"], r["task"]) for r in rows]
        missing = [t for t in set(tasks) if t not in text_emb]
        if missing:
            raise ValueError(f"missing text embeddings for {missing}")
        z = instruction_z(keys, tasks, image_emb, text_emb)
        for r, t in zip(rows, tasks):
            r["task"] = t
            r["instruction_z"] = round(z[r["key"]], 3) if r["key"] in z else None
            if r["key"] in z and z[r["key"]] < 0:
                r["evidence"]["instruction_mismatch"] = round(z[r["key"]] / Z_THRESHOLD, 4)
            issue = instruction_issue(z.get(r["key"]))
            if issue:
                r["issues"].append(issue)
    for r in rows:
        r["score"] = score(r["issues"], r["evidence"])
        r["codes"] = sorted({i["code"] for i in r["issues"]})
    rows.sort(key=lambda r: (-r["score"], tie_break(r["key"])))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows
