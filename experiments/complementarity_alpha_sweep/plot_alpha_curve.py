#!/usr/bin/env python
"""Plot α vs Top-1 curves from sweep JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("json_path", help="alpha_sweep.json from one run")
    p.add_argument("--out", default=None, help="PNG path; default alongside JSON")
    args = p.parse_args()

    data = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    numeric = [
        (float(r["alpha"]), r["top1_acc_val"])
        for r in data["results"]
        if r["alpha"] != "learned"
    ]
    numeric.sort(key=lambda t: t[0])
    xs = [t[0] for t in numeric]
    ys = [t[1] for t in numeric]

    dense = (data.get("dense_control") or {}).get("top1_acc_val")
    learned = next(
        (r["top1_acc_val"] for r in data["results"] if r["alpha"] == "learned"),
        None,
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-", color="#2563eb", lw=2, markersize=8, label="Main + α·Δ")
    if dense is not None:
        ax.axhline(dense, color="#64748b", ls="--", lw=1.5, label=f"Dense ({dense:.2f}%)")
    if learned is not None:
        ax.scatter([0.5], [learned], color="#dc2626", s=80, zorder=5, label=f"Learned g ({learned:.2f}%)")
    ax.set_xlabel("α (Δ scale)")
    ax.set_ylabel("Val Top-1 (%)")
    ax.set_title(f"{data['run_name']} — {data['dataset']}")
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = Path(args.out) if args.out else Path(args.json_path).with_name("alpha_sweep.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
