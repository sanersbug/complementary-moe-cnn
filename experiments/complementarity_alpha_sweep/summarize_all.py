#!/usr/bin/env python
"""Merge per-run α sweep JSON into one summary table + optional plot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--in-dir",
        default="results/analysis/v9_alpha_sweep",
        help="Root dir containing per-run subfolders",
    )
    p.add_argument(
        "--out",
        default="results/analysis/v9_alpha_sweep/SUMMARY.md",
    )
    p.add_argument("--plot", action="store_true", help="Write alpha_sweep_curve.png")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    runs: list[dict] = []
    for json_path in sorted(in_dir.glob("*/alpha_sweep.json")):
        runs.append(json.loads(json_path.read_text(encoding="utf-8")))

    if not runs:
        print(f"No alpha_sweep.json under {in_dir}", file=sys.stderr)
        sys.exit(1)

    lines = [
        "# V9 Main+αΔ Complementarity Sweep — Summary",
        "",
        "Post-hoc eval on trained V9 checkpoints (`Output = Main + α·Δ`).",
        "Training code unchanged; see branch `experiment/alpha-sweep-complementarity`.",
        "",
    ]

    for run in runs:
        name = run["run_name"]
        ds = run["dataset"]
        dense = run.get("dense_control") or {}
        dense_acc = dense.get("top1_acc_val")
        lines.append(f"## {name} ({ds})")
        lines.append("")
        lines.append(f"- Checkpoint: `{run['checkpoint']}`")
        lines.append(f"- Mode: `{run['alpha_mode']}`")
        if dense_acc is not None:
            lines.append(f"- Dense control: **{dense_acc:.4f}%**")
        lines.append("")
        lines.append("| α | Val Top-1 (%) | Δ vs Dense (pt) |")
        lines.append("|---|---------------|-----------------|")
        for row in run["results"]:
            acc = row["top1_acc_val"]
            delta = "—"
            if dense_acc is not None:
                delta = f"{acc - dense_acc:+.4f}"
            lines.append(f"| {row['alpha']} | **{acc:.4f}** | {delta} |")
        lines.append("")

        best = max(run["results"], key=lambda r: r["top1_acc_val"])
        alpha0 = next((r for r in run["results"] if r["alpha"] in (0, 0.0)), None)
        if alpha0 and dense_acc is not None:
            gap = abs(alpha0["top1_acc_val"] - dense_acc)
            lines.append(
                f"- α=0 vs Dense: **{gap:.4f} pt** "
                f"({'✓ degeneracy OK' if gap < 0.15 else '⚠ check'})"
            )
        lines.append(
            f"- Best α in sweep: **{best['alpha']}** → {best['top1_acc_val']:.4f}%"
        )
        lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")

    fixed_runs = [r for r in runs if r.get("alpha_mode") == "fixed"]
    plot_runs = fixed_runs or runs

    if args.plot and plot_runs:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[warn] matplotlib not installed; skip plot", file=sys.stderr)
            return

        n = len(plot_runs)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
        for ax, run in zip(axes[0], plot_runs):
            xs, ys = [], []
            for row in run["results"]:
                if row["alpha"] == "learned":
                    continue
                xs.append(float(row["alpha"]))
                ys.append(row["top1_acc_val"])
            ax.plot(xs, ys, "o-", color="#2ecc71", lw=2, markersize=8, label="V9 sweep")
            dense = (run.get("dense_control") or {}).get("top1_acc_val")
            if dense is not None:
                ax.axhline(
                    dense,
                    color="#3498db",
                    ls="--",
                    lw=1.5,
                    label=f"Dense {dense:.2f}%",
                )
            ax.set_xlabel("α")
            ax.set_ylabel("Val Top-1 (%)")
            ax.set_title(f"{run['run_name']}\n({run['dataset']})")
            ax.grid(True, alpha=0.3)
            if dense is not None or xs:
                ax.legend(fontsize=8)
        fig.tight_layout()
        plot_path = out_path.parent / "alpha_sweep_curve.png"
        fig.savefig(plot_path, dpi=150)
        print(f"Wrote {plot_path}")
        return

    if args.plot:
        print("[warn] no fixed-mode runs to plot", file=sys.stderr)


if __name__ == "__main__":
    main()
