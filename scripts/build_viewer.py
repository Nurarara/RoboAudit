"""Build the static review page in web/: small H.264 clips + joint traces for the top of the queue."""
import json
import subprocess
from pathlib import Path

import numpy as np

from roboaudit.data import load_all

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CLIPS = WEB / "clips"
TOP = 24          # episodes with clips: everything flagged plus the next near-misses
POINTS = 200      # joint samples per trace in the page


def clip(path, start, end, out):
    if out.exists():
        return
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-c:v", "libdav1d", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                    "-i", str(path), "-vf", "scale=320:-2", "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def main():
    CLIPS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / "results" / "audit.json").read_text(encoding="utf-8"))
    card = json.loads((ROOT / "results" / "report_card.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "results" / "evaluation.json").read_text(encoding="utf-8"))
    bundles = load_all()
    episodes = {e.key: (name, e) for name, b in bundles.items() for e in b["episodes"]}
    rows = audit["episodes"]
    detail = {}
    for r in rows[:TOP]:
        name, ep = episodes[r["key"]]
        cam = bundles[name]["camera"]
        idx = np.linspace(0, len(ep.state) - 1, min(POINTS, len(ep.state))).astype(int)
        span = ep.state[idx]
        lo, hi = span.min(0), span.max(0)
        norm = np.where(hi > lo, (span - lo) / np.where(hi > lo, hi - lo, 1), 0.5)
        entry = {"t": np.round(ep.timestamp[idx] - ep.timestamp[0], 3).tolist(), "names": ep.state_names,
                 "joints": np.round(norm.T, 3).tolist(), "seconds": r["seconds"]}
        if cam in ep.video and r["codes"] != ["video_missing"]:
            path, a, b = ep.video[cam]
            out = CLIPS / f"{r['key'].replace('/', '__')}.mp4"
            clip(path, a, b, out)
            entry["clip"] = f"clips/{out.name}"
        detail[r["key"]] = entry
    write_payload(audit, card, evaluation, detail)
    size = sum(p.stat().st_size for p in CLIPS.glob("*.mp4"))
    print(f"{len(detail)} episodes, {len(list(CLIPS.glob('*.mp4')))} clips, {size / 1e6:.1f} MB")


def write_payload(audit, card, evaluation, detail):
    """Attach audit evidence for every row and extract a compact contact sheet."""
    from PIL import Image
    import av

    rows = audit["episodes"]
    entries = [(key, entry) for key, entry in detail.items() if entry.get("clip")]
    issues = {row["key"]: row["issues"] for row in rows}
    comparisons = []
    if entries:
        sheet = Image.new("RGB", (160, 90 * len(entries)))
        for index, (key, entry) in enumerate(entries):
            with av.open(str(WEB / entry["clip"])) as container:
                poster_time = min(1.0 + (index % 4) * 1.5, entry["seconds"] / 2)
                freeze = next((i for i in issues[key] if i["code"] == "frozen_video"), None)
                sample_ids = []
                if freeze:
                    fps = float(container.streams.video[0].average_rate)
                    start = freeze["start_s"]
                    end = start + freeze["frames"] / fps
                    inside = [i for i, t in enumerate(entry["t"]) if start <= t < end]
                    if len(inside) >= 2:
                        sample_ids = [inside[0], inside[-1]]
                entry.pop("comparison", None)
                poster = None
                pair = []
                for frame in container.decode(video=0):
                    if frame.time >= poster_time and poster is None:
                        poster = frame.to_image()
                    if sample_ids and frame.time >= entry["t"][sample_ids[0]] - 1e-6:
                        pair.append((sample_ids.pop(0), frame.to_image()))
                    if poster is not None and not sample_ids:
                        break
                if len(pair) == 2:
                    entry["comparison"] = {"row": len(comparisons), "indices": [i for i, _ in pair]}
                    comparisons.append([image for _, image in pair])
                image = (poster or frame.to_image()).resize((160, 90), Image.Resampling.LANCZOS)
                sheet.paste(image, (0, index * 90))
                entry["thumbnail"] = index
        sheet.save(WEB / "previews.webp", quality=88)
    if comparisons:
        pairs = Image.new("RGB", (640, 180 * len(comparisons)))
        for y, images in enumerate(comparisons):
            for x, image in enumerate(images):
                pairs.paste(image.resize((320, 180)), (320 * x, 180 * y))
        pairs.save(WEB / "comparisons.webp", quality=94)
    payload = {"summary": audit["summary"], "queue": [{k: r[k] for k in ("rank", "key", "dataset", "task", "seconds", "frames", "evidence",
                                                                     "score", "codes", "issues")} for r in rows],
               "detail": detail, "report": card, "evaluation": {k: evaluation[k] for k in
                                                               ("pooled", "pooled_families", "pooled_clean_flagged",
                                                                "auc_mean", "protocol")}}
    (WEB / "data.js").write_text("window.ROBOAUDIT = " + json.dumps(payload, separators=(",", ":")) + ";\n",
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
