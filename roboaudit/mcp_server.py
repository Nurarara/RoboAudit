"""MCP server: lets an AI assistant query a finished RoboAudit run.

It reads results/audit.json and results/report_card.json only, so it needs no dataset
download. Run:  python -m roboaudit.mcp_server   (stdio transport)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

RESULTS = Path(os.environ.get("ROBOAUDIT_RESULTS", Path(__file__).resolve().parents[1] / "results"))
server = _Server("roboaudit")


def _audit():
    return json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))["episodes"]


def _brief(row):
    return {"rank": row["rank"], "key": row["key"], "score": row["score"], "issues": row["codes"],
            "task": row["task"], "seconds": row["seconds"]}


def top_episodes(n: int = 10, dataset: str = "") -> list[dict]:
    """The n episodes most worth reviewing first, optionally for one dataset."""
    rows = [r for r in _audit() if not dataset or r["dataset"] == dataset]
    return [_brief(r) for r in rows[:max(1, min(n, 200))]]


def explain_episode(key: str) -> dict:
    """Every finding for one episode, e.g. 'unitreeh1_fold_clothes/0032', with the evidence behind its rank."""
    for r in _audit():
        if r["key"] == key:
            near = sorted(r["evidence"].items(), key=lambda kv: -kv[1])[:3]
            return {**_brief(r), "findings": r["issues"], "closest_to_threshold": dict(near),
                    "instruction_z": r.get("instruction_z")}
    return {"error": f"No episode '{key}'. Keys look like 'dataset/0007'."}


def dataset_report(dataset: str = "") -> dict:
    """Report card, quirks and coverage summary per dataset."""
    data = json.loads((RESULTS / "report_card.json").read_text(encoding="utf-8"))
    cards = [c for c in data["report_cards"] if not dataset or c["dataset"] == dataset]
    for c in cards:
        cov = data["coverage"][c["dataset"]]
        c["coverage"] = {k: cov[k] for k in ("occupied_cells", "thin_cells", "thin_share_of_occupied")}
    return {"datasets": cards}


for _fn in (top_episodes, explain_episode, dataset_report):
    server.tool()(_fn)


if __name__ == "__main__":
    server.run()
