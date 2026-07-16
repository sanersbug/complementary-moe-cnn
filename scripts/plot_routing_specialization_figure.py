#!/usr/bin/env python3
"""Publication figure: substitute stage routing + V9b class-conditional delta."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.stats import linregress, spearmanr

ROOT = Path(__file__).resolve().parents[1]

# tab:expert_utilization — V2 substitute, CIFAR-100 val, seed 42
V2_STAGE_LIGHT = np.array([47.4, 63.0, 18.1])
V2_STAGE_HEAVY = np.array([52.6, 37.0, 81.9])
STAGE_LABELS = ["Stage 0\n(shallow)", "Stage 1\n(mid)", "Stage 2\n(deep)"]


def load_routing_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["routing"]


def per_class_arrays(routing: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = routing["num_classes"]
    err, delta, acc, cls_ids = [], [], [], []
    for c in range(n):
        row = routing["per_class"][str(c)]
        if row["n"] <= 0:
            continue
        cls_ids.append(c)
        acc.append(row["acc_pct"])
        err.append(100.0 - row["acc_pct"])
        delta.append(row["delta_active_pct"])
    return (
        np.asarray(cls_ids, dtype=int),
        np.asarray(err),
        np.asarray(delta),
        np.asarray(acc),
    )


def block_matrix(routing: dict, order: np.ndarray) -> np.ndarray:
    """Return (n_classes, n_blocks) delta activation matrix in given class order."""
    blocks = sorted(
        routing["per_class"]["0"].get("per_block", {}).keys(),
        key=lambda k: int(k.split("_")[1]),
    )
    n_blocks = len(blocks)
    mat = np.zeros((len(order), n_blocks), dtype=float)
    for i, c in enumerate(order):
        row = routing["per_class"][str(int(c))]
        for j, bk in enumerate(blocks):
            mat[i, j] = row["per_block"][bk]["delta_active_pct"]
    return mat, [f"B{int(b.split('_')[1])}" for b in blocks]


def plot_figure(
    routing: dict,
    *,
    out_pdf: Path,
    out_png: Path | None,
    rho_override: float | None = None,
) -> None:
    cls_ids, err, delta, acc = per_class_arrays(routing)
    rho_val, _ = spearmanr(err, delta)
    if rho_override is not None:
        rho_val = rho_override
    summary_rho = routing.get("summary", {}).get("spearman_delta_vs_error_rate")
    if summary_rho is not None:
        rho_val = float(summary_rho)

    order = np.argsort(-err)  # hardest classes at top
    heat_mat, block_labels = block_matrix(routing, order)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    fig = plt.figure(figsize=(7.0, 5.6))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.35, 1.0],
        width_ratios=[1.15, 0.85],
        hspace=0.38,
        wspace=0.28,
    )

    # --- (a) Class × block heatmap (sorted by difficulty) ---
    ax_hm = fig.add_subplot(gs[0, :])
    im = ax_hm.imshow(
        heat_mat,
        aspect="auto",
        cmap="YlOrRd",
        vmin=0,
        vmax=max(60.0, float(np.percentile(heat_mat, 98))),
        interpolation="nearest",
    )
    ax_hm.set_xticks(range(len(block_labels)))
    ax_hm.set_xticklabels(block_labels)
    ax_hm.set_xlabel("MoE block index (depth increases $\\rightarrow$)")
    ax_hm.set_ylabel("Classes sorted by error rate (harder $\\uparrow$)")
    ax_hm.set_yticks([0, 49, 99])
    ax_hm.set_yticklabels(["Hardest", "Mid", "Easiest"])
    ax_hm.set_title(
        "(a) Class-conditional Narrow $\\Delta$ activation (V9b full, CIFAR-100 val)",
        loc="left",
        fontweight="bold",
    )
    for x in (1.5, 3.5):
        ax_hm.axvline(x + 0.5, color="white", lw=1.2, alpha=0.85)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02)
    cbar.set_label("$\\Delta$ active (%)", rotation=270, labelpad=12)

    # --- (b) Scatter: error vs delta ---
    ax_sc = fig.add_subplot(gs[1, 0])
    sc = ax_sc.scatter(
        err,
        delta,
        c=err,
        cmap="coolwarm",
        s=22,
        alpha=0.82,
        edgecolors="0.35",
        linewidths=0.35,
        vmin=0,
        vmax=max(err.max(), 1.0),
    )
    slope, intercept, _, _, _ = linregress(err, delta)
    xs = np.linspace(err.min(), err.max(), 100)
    ax_sc.plot(xs, slope * xs + intercept, color="#2c3e50", lw=1.6, ls="--", alpha=0.9)
    ax_sc.text(
        0.04,
        0.96,
        f"Spearman $\\rho = {rho_val:+.2f}$",
        transform=ax_sc.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.75", alpha=0.95),
    )
    ax_sc.set_xlabel("Class error rate (%)")
    ax_sc.set_ylabel("Mean $\\Delta$ activation (%)")
    ax_sc.set_title(
        "(b) Difficulty vs. complementary routing",
        loc="left",
        fontweight="bold",
    )
    ax_sc.grid(True, alpha=0.25, lw=0.6)
    ax_sc.set_xlim(left=-1)
    ax_sc.set_ylim(bottom=-1)

    # --- (c) V2 stage-wise Light / Heavy bars ---
    ax_bar = fig.add_subplot(gs[1, 1])
    x = np.arange(len(STAGE_LABELS))
    w = 0.36
    b_light = ax_bar.bar(
        x - w / 2,
        V2_STAGE_LIGHT,
        width=w,
        label="Light expert",
        color="#5DADE2",
        edgecolor="0.25",
        linewidth=0.5,
    )
    b_heavy = ax_bar.bar(
        x + w / 2,
        V2_STAGE_HEAVY,
        width=w,
        label="Heavy expert",
        color="#E67E22",
        edgecolor="0.25",
        linewidth=0.5,
    )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(STAGE_LABELS)
    ax_bar.set_ylabel("Argmax selection (%)")
    ax_bar.set_ylim(0, 100)
    ax_bar.set_title(
        "(c) Substitute routing by stage (V2, CIFAR-100 val)",
        loc="left",
        fontweight="bold",
    )
    ax_bar.legend(loc="upper center", frameon=True, ncol=1, fontsize=7.5)
    ax_bar.grid(axis="y", alpha=0.25, lw=0.6)
    for bars in (b_light, b_heavy):
        for rect in bars:
            h = rect.get_height()
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.suptitle(
        "Routing specialization: substitute stage selection vs. complementary class-conditional $\\Delta$",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    if out_png is not None:
        fig.savefig(out_png)
    plt.close(fig)
    print(f"Wrote {out_pdf}")
    if out_png is not None:
        print(f"Wrote {out_png}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--json",
        default=str(
            ROOT
            / "results/analysis/v9_class_conditional_routing/p5_v9b_main_delta_narrow_s42_cifar100_val.json"
        ),
    )
    p.add_argument(
        "--out-pdf",
        default=str(ROOT / "paper/Neurocomputing/figures/routing_specialization.pdf"),
    )
    p.add_argument(
        "--out-png",
        default=str(ROOT / "paper/Neurocomputing/figures/routing_specialization.png"),
    )
    args = p.parse_args()
    routing = load_routing_json(Path(args.json))
    plot_figure(
        routing,
        out_pdf=Path(args.out_pdf),
        out_png=Path(args.out_png) if args.out_png else None,
    )


if __name__ == "__main__":
    main()
