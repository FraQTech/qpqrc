
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


TRIALS: List[Dict[str, Any]] = [
    {
        "name": "trial0_current_like",
        "desc": "Current-like task, add nonlinear/mahal variants for fair comparison.",
        "args": [
            "--n-out", "5",
            "--tau", "0.20",
            "--coupling-scale", "0.90",
            "--output-detuning", "0.50",
            "--window-length", "10",
            "--horizons", "1,2",
            "--shots", "128",
            "--readout-error-p", "0.01",
            "--anomaly-severity", "strong",
        ],
    },
    {
        "name": "trial1_large_reservoir",
        "desc": "Richer reservoir with more outputs and longer interaction time.",
        "args": [
            "--n-out", "8",
            "--tau", "0.35",
            "--coupling-scale", "1.30",
            "--output-detuning", "0.30",
            "--window-length", "12",
            "--horizons", "1,2,3",
            "--shots", "128",
            "--readout-error-p", "0.01",
            "--anomaly-severity", "strong",
        ],
    },
    {
        "name": "trial2_harder_task",
        "desc": "Noisier and less trivially autoregressive benchmark.",
        "args": [
            "--n-out", "8",
            "--tau", "0.35",
            "--coupling-scale", "1.30",
            "--output-detuning", "0.30",
            "--window-length", "12",
            "--horizons", "1,2,3",
            "--shots", "64",
            "--readout-error-p", "0.02",
            "--measurement-loss-p", "0.01",
            "--anomaly-severity", "medium",
        ],
    },
    {
        "name": "trial3_harder_task_no_deltas",
        "desc": "Same harder task but without appended input deltas.",
        "args": [
            "--n-out", "8",
            "--tau", "0.35",
            "--coupling-scale", "1.30",
            "--output-detuning", "0.30",
            "--window-length", "12",
            "--horizons", "1,2,3",
            "--shots", "64",
            "--readout-error-p", "0.02",
            "--measurement-loss-p", "0.01",
            "--anomaly-severity", "medium",
            "--disable-window-deltas",
        ],
    },
    {
        "name": "trial4_big_reservoir_harder",
        "desc": "Most aggressive honest trial.",
        "args": [
            "--n-out", "10",
            "--tau", "0.45",
            "--coupling-scale", "1.50",
            "--output-detuning", "0.25",
            "--window-length", "12",
            "--horizons", "1,2,3",
            "--shots", "64",
            "--readout-error-p", "0.02",
            "--measurement-loss-p", "0.01",
            "--anomaly-severity", "medium",
        ],
    },
]


def choose_primary_metric(payload: Dict[str, Any], model_name: str) -> float:
    return float(payload["trace_metrics"]["tail_mean"][model_name]["auroc"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a pack of reservoir-vs-raw trials.")
    parser.add_argument("--script", type=Path, default=Path("./reservoir_vs_raw_variants_v43.py"))
    parser.add_argument("--outdir", type=Path, default=Path("./v43_trial_pack"))
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []

    for trial in TRIALS:
        out_json = args.outdir / f"{trial['name']}.json"
        cmd = [
            sys.executable,
            str(args.script),
            "--save-json", str(out_json),
            "--seed", str(args.seed),
        ]
        if args.no_progress:
            cmd.append("--no-progress")
        cmd.extend(trial["args"])

        print(f"\nRunning {trial['name']}: {trial['desc']}")
        subprocess.run(cmd, check=True)

        payload = json.loads(out_json.read_text())

        candidates = payload["trace_metrics"]["tail_mean"]
        ranked = sorted(
            ((name, choose_primary_metric(payload, name)) for name in candidates),
            key=lambda kv: kv[1],
            reverse=True,
        )
        best_name, best_score = ranked[0]
        reservoir_best = max(
            (score for name, score in ranked if name.startswith("reservoir_")),
            default=float("nan"),
        )
        raw_best = max(
            (score for name, score in ranked if name.startswith("raw_")),
            default=float("nan"),
        )
        summary_rows.append(
            {
                "trial": trial["name"],
                "description": trial["desc"],
                "best_model": best_name,
                "best_tail_mean_auroc": best_score,
                "best_reservoir_tail_mean_auroc": reservoir_best,
                "best_raw_tail_mean_auroc": raw_best,
                "reservoir_minus_raw": reservoir_best - raw_best,
                "json_file": str(out_json),
            }
        )

    out = {
        "seed": args.seed,
        "trials": summary_rows,
    }
    summary_path = args.outdir / "trial_summary.json"
    summary_path.write_text(json.dumps(out, indent=2))

    print("\n=== Trial summary (tail-mean trace AUROC) ===")
    for row in summary_rows:
        print(
            f"{row['trial']:>24s} | best={row['best_model']:<24s} "
            f"| best_res={row['best_reservoir_tail_mean_auroc']:.4f} "
            f"| best_raw={row['best_raw_tail_mean_auroc']:.4f} "
            f"| margin={row['reservoir_minus_raw']:+.4f}"
        )
    print(f"\nSaved summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
