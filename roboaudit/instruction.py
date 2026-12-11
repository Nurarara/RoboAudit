"""Does the video look like the task its instruction names? A CLIP check.

Three colour keyframes (10%, 50%, 90% of the episode) are embedded with CLIP and compared
with the episode's instruction text. Raw CLIP similarity depends a lot on how a task is
worded, so an episode is judged against the other episodes that carry the same instruction:
a robust z-score far below its group means the pictures look unlike the rest of that task,
which is what a mislabelled instruction looks like. Needs several episodes per instruction.
"""
from __future__ import annotations

from collections import defaultdict

import av
import numpy as np

MODEL = ("ViT-B-32", "laion2b_s34b_b79k")
Z_THRESHOLD = -4.0
MIN_GROUP = 5


def keyframes(episodes, camera: str, fractions=(0.1, 0.5, 0.9)) -> dict[str, list]:
    """Return {episode key: [PIL images]} decoded at the given fractions of each episode."""
    wanted = defaultdict(list)
    for ep in episodes:
        path, start, end = ep.video[camera]
        for f in fractions:
            wanted[str(path)].append((start + f * (end - start), ep.key))
    out = defaultdict(list)
    for path, targets in wanted.items():
        targets.sort()
        container = av.open(path)
        stream = container.streams.video[0]
        base = float(stream.time_base)
        j = 0
        for frame in container.decode(stream):
            t = float(frame.pts * base)
            while j < len(targets) and t >= targets[j][0]:
                out[targets[j][1]].append(frame.to_image())
                j += 1
            if j == len(targets):
                break
        container.close()
    return dict(out)


class Clip:
    def __init__(self):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL[0], pretrained=MODEL[1])
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(MODEL[0])

    def images(self, images) -> np.ndarray:
        with self.torch.no_grad():
            emb = self.model.encode_image(self.torch.stack([self.preprocess(im) for im in images]))
        emb = (emb / emb.norm(dim=-1, keepdim=True)).mean(dim=0)
        return (emb / emb.norm()).numpy()

    def texts(self, texts: list[str]) -> dict[str, np.ndarray]:
        with self.torch.no_grad():
            emb = self.model.encode_text(self.tokenizer(texts))
        emb = (emb / emb.norm(dim=-1, keepdim=True)).numpy()
        return dict(zip(texts, emb))


def instruction_z(keys: list[str], tasks: list[str], image_emb: dict, text_emb: dict) -> dict[str, float]:
    """Robust z of image-to-instruction similarity within each instruction group."""
    sims = {k: float(text_emb[t] @ image_emb[k]) for k, t in zip(keys, tasks) if k in image_emb}
    groups = defaultdict(list)
    for k, t in zip(keys, tasks):
        if k in sims:
            groups[t].append(k)
    out = {}
    for members in groups.values():
        if len(members) < MIN_GROUP:
            continue
        s = np.array([sims[k] for k in members])
        med = np.median(s)
        mad = 1.4826 * np.median(np.abs(s - med)) or s.std() or 1.0
        for k, v in zip(members, s):
            out[k] = float((v - med) / mad)
    return out


def instruction_issue(z: float | None) -> dict | None:
    if z is not None and z <= Z_THRESHOLD:
        return dict(code="instruction_mismatch", severity="high",
                    detail="The keyframes look unlike the other episodes that carry this instruction.",
                    robust_z=round(z, 2))
    return None
