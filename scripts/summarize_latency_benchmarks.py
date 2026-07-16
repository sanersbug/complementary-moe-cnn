#!/usr/bin/env python3
"""汇总 latency JSON → Markdown 表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--latency-dir", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.latency_dir)
    lines = [
        "# Inference latency summary",
        "",
        "| experiment | batch | ms/img | ms/batch | img/s | device |",
        "|------------|-------|--------|----------|-------|--------|",
    ]
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        exp = path.stem
        device = data.get("device", "")
        for b in data.get("benchmarks", []):
            bs = b.get("batch_size")
            lines.append(
                f"| {exp} | {bs} | {b.get('latency_ms_per_image')} | "
                f"{b.get('latency_ms_per_batch')} | {b.get('throughput_img_per_s')} | {device} |"
            )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
