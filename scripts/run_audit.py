"""Audit the real datasets and write the ranked review queue."""
import csv
import json
from collections import Counter
from pathlib import Path

from roboaudit.audit import audit
from roboaudit.data import clip_embeddings, load_all

ROOT = Path(__file__).resolve().parents[1]


def main():
    bundles = load_all()
    images, texts = clip_embeddings(bundles)
    rows = audit(bundles, images, texts)
    (ROOT / "results").mkdir(exist_ok=True)
    summary = dict(
        episodes=len(rows), frames=sum(r["frames"] for r in rows),
        datasets={name: dict(episodes=len(b["episodes"]), camera=b["camera"], fps=b["episodes"][0].fps,
                             robot_state_dims=int(b["episodes"][0].state.shape[1]),
                             flagged=sum(1 for r in rows if r["dataset"] == name and r["issues"]),
                             sync_lag_frames=next(r["sync_lag_frames"] for r in rows if r["dataset"] == name),
                             sync_check_used=next(r["sync_reliable"] for r in rows if r["dataset"] == name))
                  for name, b in bundles.items()},
        issues=dict(Counter(i["code"] for r in rows for i in r["issues"])),
        flagged_episodes=sum(1 for r in rows if r["issues"]))
    (ROOT / "results" / "audit.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1), encoding="utf-8")
    with (ROOT / "results" / "queue.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "key", "dataset", "episode", "score", "issues", "task", "seconds"])
        for r in rows:
            w.writerow([r["rank"], r["key"], r["dataset"], r["episode"], r["score"], ";".join(r["codes"]), r["task"], r["seconds"]])
    print(json.dumps(summary, indent=1))
    for r in rows[:12]:
        print(r["rank"], r["key"], r["score"], r["codes"])


if __name__ == "__main__":
    main()
