"""Relate episode success to the initial block positions, from a ``generate.py`` log (CPU only, stdlib).

``generate.py`` prints one line per episode, failures included (the dataset holds only the successes):

    [EpisodeInit] {"episode": 3, "env": 1, "success": false, "sm_success": false, "env_success": false,
                   "pos": {"green_block": [x, y], "blue_block": [x, y], "red_block": [x, y]}}

Positions are env-local metres, the frame of the dataset column ``object_position.<name>``.

Usage:
    python scripts/datagen/analyze_probe_log.py logs/v2/probe_reach.log [more.log ...]
        [--judge success|sm_success|env_success] [--bins 3] [--min-n 2] [--base-xy 3.3 0.35]
        [--png out.png] [--json out.json]

Per block it prints success by x bin, by y bin, by distance from the robot base (reach is radial), and a
bins x bins grid of ok/total; cells with a success rate below 50% (at least --min-n episodes) are flagged.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

LINE = re.compile(r"\[EpisodeInit\]\s*(\{.*\})")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROBOT_BASE_XY = (3.3, 0.35)  # env-local, from the task cfg (robot.init_state.pos)


def parse_log(text: str) -> list[dict]:
    """All ``[EpisodeInit]`` records of a log, in order."""
    records = []
    for raw in ANSI.sub("", text).splitlines():
        match = LINE.search(raw)
        if match:
            try:
                records.append(json.loads(match.group(1)))
            except json.JSONDecodeError:
                continue
    return records


def _edges(values: list[float], bins: int) -> list[float]:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    return [lo + (hi - lo) * i / bins for i in range(bins)] + [hi]


def _bin(value: float, edges: list[float]) -> int:
    for i in range(len(edges) - 2, -1, -1):
        if value >= edges[i]:
            return i
    return 0


def _rate(ok: int, n: int) -> float | None:
    return ok / n if n else None


def summarize(records: list[dict], judge: str = "success", bins: int = 3, base_xy=ROBOT_BASE_XY) -> dict:
    """Success counts overall and per block by x, y, distance from the base, and 2D cell."""
    usable = [r for r in records if judge in r and "pos" in r]
    names = sorted({n for r in usable for n in r["pos"]})
    summary: dict = {
        "judge": judge,
        "episodes": len(usable),
        "successes": sum(bool(r[judge]) for r in usable),
        "agreement": None,
        "objects": {},
    }
    both = [r for r in usable if "sm_success" in r and "env_success" in r]
    if both:
        summary["agreement"] = {
            "episodes": len(both),
            "sm_only": sum(r["sm_success"] and not r["env_success"] for r in both),
            "env_only": sum(r["env_success"] and not r["sm_success"] for r in both),
            "both": sum(r["sm_success"] and r["env_success"] for r in both),
            "neither": sum(not r["sm_success"] and not r["env_success"] for r in both),
        }
    for name in names:
        rows = [(r["pos"][name][0], r["pos"][name][1], bool(r[judge])) for r in usable if name in r["pos"]]
        xs, ys = [p[0] for p in rows], [p[1] for p in rows]
        dist = [math.hypot(x - base_xy[0], y - base_xy[1]) for x, y, _ in rows]
        entry: dict = {"n": len(rows), "ok": sum(p[2] for p in rows), "failed_positions": [], "marginals": {}}
        entry["failed_positions"] = [[round(x, 3), round(y, 3)] for x, y, ok in rows if not ok]
        for label, values in (("x", xs), ("y", ys), ("dist_from_base", dist)):
            edges = _edges(values, bins)
            cells = [{"lo": edges[i], "hi": edges[i + 1], "n": 0, "ok": 0} for i in range(bins)]
            for value, (_, _, ok) in zip(values, rows):
                cell = cells[_bin(value, edges)]
                cell["n"] += 1
                cell["ok"] += int(ok)
            entry["marginals"][label] = cells
        xe, ye = _edges(xs, bins), _edges(ys, bins)
        grid = [[{"n": 0, "ok": 0} for _ in range(bins)] for _ in range(bins)]  # grid[x bin][y bin]
        for x, y, ok in rows:
            cell = grid[_bin(x, xe)][_bin(y, ye)]
            cell["n"] += 1
            cell["ok"] += int(ok)
        entry["grid"] = {"x_edges": xe, "y_edges": ye, "cells": grid}
        summary["objects"][name] = entry
    return summary


def _fmt(cell: dict) -> str:
    return f"{cell['ok']}/{cell['n']}" if cell["n"] else "-"


def format_report(summary: dict, min_n: int = 2) -> str:
    lines = []
    n, ok = summary["episodes"], summary["successes"]
    lines.append(f"judge={summary['judge']}: {ok}/{n} episodes succeeded" + (f" ({ok / n:.0%})" if n else ""))
    agree = summary["agreement"]
    if agree:
        lines.append(
            "state machine vs env judgment over "
            f"{agree['episodes']} episodes: both {agree['both']}, neither {agree['neither']}, "
            f"state-machine-only {agree['sm_only']}, env-only {agree['env_only']}"
        )
    for name, entry in summary["objects"].items():
        lines.append("")
        lines.append(f"== {name}: {entry['ok']}/{entry['n']} ok ==")
        for label, cells in entry["marginals"].items():
            parts = [f"[{c['lo']:.3f},{c['hi']:.3f}] {_fmt(c)}" for c in cells]
            lines.append(f"  by {label:<15} " + " | ".join(parts))
        grid = entry["grid"]
        lines.append("  grid (rows = x bin low->high, columns = y bin low->high); ! = rate < 50% with n >= min-n")
        header = "    x\\y      " + " ".join(f"{grid['y_edges'][j]:.2f}-{grid['y_edges'][j + 1]:.2f}".center(11) for j in range(len(grid["cells"])))
        lines.append(header)
        for i, row in enumerate(grid["cells"]):
            flags = []
            for cell in row:
                text = _fmt(cell)
                if cell["n"] >= min_n and cell["ok"] / cell["n"] < 0.5:
                    text += "!"
                flags.append(text.center(11))
            lines.append(f"    {grid['x_edges'][i]:.2f}-{grid['x_edges'][i + 1]:.2f} " + " ".join(flags))
        if entry["failed_positions"]:
            lines.append("  failed initial (x, y): " + ", ".join(f"({x:.3f}, {y:.3f})" for x, y in entry["failed_positions"]))
    return "\n".join(lines)


def save_png(records: list[dict], judge: str, path: Path, base_xy=ROBOT_BASE_XY) -> bool:
    """Scatter of initial positions per block, green = success, red = failure. False when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    usable = [r for r in records if judge in r and "pos" in r]
    names = sorted({n for r in usable for n in r["pos"]})
    fig, axes = plt.subplots(1, max(len(names), 1), figsize=(4.5 * max(len(names), 1), 4.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        for ok, color in ((True, "tab:green"), (False, "tab:red")):
            pts = [r["pos"][name] for r in usable if name in r["pos"] and bool(r[judge]) == ok]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], c=color, s=22, label="success" if ok else "fail")
        ax.scatter([base_xy[0]], [base_xy[1]], marker="^", c="k", label="robot base")
        ax.set_title(name)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path, help="generate.py log files")
    parser.add_argument("--judge", default="success", choices=["success", "sm_success", "env_success"])
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--min-n", type=int, default=2)
    parser.add_argument("--base-xy", type=float, nargs=2, default=list(ROBOT_BASE_XY), metavar=("X", "Y"))
    parser.add_argument("--png", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None, dest="json_out")
    args = parser.parse_args(argv)

    records: list[dict] = []
    for path in args.logs:
        records += parse_log(path.read_text(errors="replace"))
    if not records:
        print("no [EpisodeInit] lines found (log from before the v2 generate.py, or no episode finished yet)", file=sys.stderr)
        return 1
    summary = summarize(records, args.judge, args.bins, tuple(args.base_xy))
    print(format_report(summary, args.min_n))
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2))
    if args.png and not save_png(records, args.judge, args.png, tuple(args.base_xy)):
        print("matplotlib not available; skipped --png", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
