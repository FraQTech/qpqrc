
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot v43 trial-pack summary.")
    parser.add_argument("--summary-json", type=Path, default=Path("./v43_trial_pack/trial_summary.json"))
    parser.add_argument("--save-stem", type=str, default="v43_trial_pack_summary")
    args = parser.parse_args()

    data = json.loads(args.summary_json.read_text())
    rows = data["trials"]

    trials = [r["trial"] for r in rows]
    res = [r["best_reservoir_tail_mean_auroc"] for r in rows]
    raw = [r["best_raw_tail_mean_auroc"] for r in rows]
    margin = [r["reservoir_minus_raw"] for r in rows]

    x = np.arange(len(trials))
    w = 0.36

    plt.figure(figsize=(10, 5))
    plt.bar(x - w / 2, res, width=w, label="Best reservoir variant")
    plt.bar(x + w / 2, raw, width=w, label="Best raw variant")
    plt.xticks(x, trials, rotation=20, ha="right")
    plt.ylim(0.0, 1.0)
    plt.ylabel("Trace tail-mean AUROC")
    plt.title("Reservoir-vs-raw trial pack")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.save_stem}_comparison.png", dpi=220, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 4.5))
    plt.bar(x, margin)
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xticks(x, trials, rotation=20, ha="right")
    plt.ylabel("Reservoir minus raw")
    plt.title("Reservoir advantage margin by trial")
    plt.tight_layout()
    plt.savefig(f"{args.save_stem}_margin.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(f"Saved: {Path(f'{args.save_stem}_comparison.png').resolve()}")
    print(f"Saved: {Path(f'{args.save_stem}_margin.png').resolve()}")


if __name__ == "__main__":
    main()
