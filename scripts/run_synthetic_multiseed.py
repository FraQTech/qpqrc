from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List


def load_engine(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load engine module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_seeds(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def q(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def cli_from_config(cfg: Dict[str, Any], seed: int, save_json: Path, engine_path: Path) -> List[str]:
    t = cfg["configs"]["trace"]
    r = cfg["configs"]["reservoir"]
    w = cfg["configs"]["window"]
    e = cfg["configs"]["experiment"]

    cmd = [
        sys.executable,
        str(engine_path),
        "--device", q(t["device"]),
        "--seed", q(seed),
        "--save-json", str(save_json),
        "--num-sites", q(t["num_sites"]),
        "--num-steps", q(t["num_steps"]),
        "--dt", q(t["dt"]),
        "--shots", q(t["shots"]),
        "--omega-start", q(t["omega_start"]),
        "--omega-end", q(t["omega_end"]),
        "--delta-start", q(t["delta_start"]),
        "--delta-end", q(t["delta_end"]),
        "--c6", q(t["c6"]),
        "--readout-error-p", q(t["readout_error_p"]),
        "--measurement-loss-p", q(t["measurement_loss_p"]),
        "--n-in", q(r["n_in"]),
        "--n-out", q(r["n_out"]),
        "--tau", q(r["tau"]),
        "--input-scale", q(r["input_scale"]),
        "--output-drive", q(r["output_drive"]),
        "--output-detuning", q(r["output_detuning"]),
        "--coupling-scale", q(r["coupling_scale"]),
        "--window-length", q(w["length"]),
        "--window-stride", q(w["stride"]),
        "--horizons", ",".join(str(x) for x in w["horizons"]),
        "--num-train-normal-traces", q(e["num_train_normal_traces"]),
        "--num-test-normal-traces", q(e["num_test_normal_traces"]),
        "--num-test-anomalous-traces-per-type", q(e["num_test_anomalous_traces_per_type"]),
        "--anomaly-types", ",".join(e["anomaly_types"]),
        "--anomaly-severity", q(e["anomaly_severity"]),
        "--ridge-alpha", q(e["ridge_alpha"]),
        "--smooth-width", q(e["smooth_width"]),
        "--trace-topk", q(e["trace_topk"]),
        "--tail-fraction", q(e["tail_fraction"]),
        "--pca-var-explained", q(e["pca_var_explained"]),
        "--iforest-contamination", q(e["iforest_contamination"]),
        "--ocsvm-nu", q(e["ocsvm_nu"]),
        "--ocsvm-gamma", q(e["ocsvm_gamma"]),
        "--predict-mode", q(e["predict_mode"]),
        "--delta-mix", q(e["delta_mix"]),
        "--score-tail-boost", q(e["score_tail_boost"]),
        "--score-cusum-boost", q(e["score_cusum_boost"]),
        "--score-center-quantile", q(e["score_center_quantile"]),
        "--no-progress",
    ]

    if not r["collect_x"]:
        cmd.append("--disable-x")
    if not r["collect_z"]:
        cmd.append("--disable-z")
    if not r["collect_zz"]:
        cmd.append("--disable-zz")
    if not r["collect_stepwise"]:
        cmd.append("--no-stepwise")
    if not w["append_deltas"]:
        cmd.append("--disable-window-deltas")

    return cmd


def summarise(vals: List[float]) -> Dict[str, float]:
    vals = [float(v) for v in vals]
    return {
        "mean": mean(vals),
        "std": pstdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run qrydberg_qpr_reservoir_v42.py across multiple seeds and aggregate results.")
    parser.add_argument("--engine-path", type=Path, default=Path("./src/qpqrc_engine.py"))
    parser.add_argument("--config-json", type=Path, default=Path("./results/synthetic_seed3_results.json"))
    parser.add_argument("--seeds", type=str, default="3,11,19,27,35")
    parser.add_argument("--outdir", type=Path, default=Path("./results/synthetic_multiseed_runs"))
    parser.add_argument("--summary-json", type=Path, default=Path("./results/synthetic_multiseed_summary.json"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config_json.read_text())
    seeds = parse_seeds(args.seeds)
    engine = load_engine(args.engine_path)

    per_seed: List[Dict[str, Any]] = []

    for seed in seeds:
        out_path = args.outdir / f"seed_{seed}.json"
        cmd = cli_from_config(cfg, seed, out_path, args.engine_path)
        print(f"Running seed {seed} -> {out_path}")
        subprocess.run(cmd, check=True)

        result = json.loads(out_path.read_text())
        per_seed.append(
            {
                "seed": seed,
                "file": str(out_path),
                "window_predictive": result["window_metrics"]["predictive"],
                "trace_predictive_max": result["trace_metrics"]["max"]["predictive"],
                "trace_predictive_topk_mean": result["trace_metrics"]["topk_mean"]["predictive"],
                "trace_predictive_tail_mean": result["trace_metrics"]["tail_mean"]["predictive"],
                "trace_predictive_cusum": result["trace_metrics"]["cusum_max"]["predictive"],
                "trace_breakdown_max_predictive": result["trace_breakdown"]["max"]["predictive"],
                "trace_breakdown_tail_predictive": result["trace_breakdown"]["tail_mean"]["predictive"],
                "trace_breakdown_cusum_predictive": result["trace_breakdown"]["cusum_max"]["predictive"],
                "trace_criticality_max_predictive": result["trace_criticality_metrics"]["max"]["predictive"],
                "trace_criticality_tail_predictive": result["trace_criticality_metrics"]["tail_mean"]["predictive"],
                "trace_criticality_cusum_predictive": result["trace_criticality_metrics"]["cusum_max"]["predictive"],
                "positive_prevalence": result.get("positive_prevalence", {}),
                "feature_dim": result["feature_dim"],
            }
        )

    def ex(path: List[str]) -> List[float]:
        vals = []
        for row in per_seed:
            cur: Any = row
            for key in path:
                cur = cur[key]
            vals.append(float(cur))
        return vals

    summary = {
        "engine_path": str(args.engine_path),
        "config_json": str(args.config_json),
        "seeds": seeds,
        "aggregate": {
            "window_predictive_auroc": summarise(ex(["window_predictive", "auroc"])),
            "window_predictive_auprc": summarise(ex(["window_predictive", "auprc"])),
            "trace_predictive_max_auroc": summarise(ex(["trace_predictive_max", "auroc"])),
            "trace_predictive_tail_mean_auroc": summarise(ex(["trace_predictive_tail_mean", "auroc"])),
            "trace_predictive_cusum_auroc": summarise(ex(["trace_predictive_cusum", "auroc"])),
            "predictive_tail_drift_auroc": summarise(ex(["trace_breakdown_tail_predictive", "drift", "auroc"])),
            "predictive_tail_atom_loss_auroc": summarise(ex(["trace_breakdown_tail_predictive", "atom_loss", "auroc"])),
            "predictive_tail_field_spike_auroc": summarise(ex(["trace_breakdown_tail_predictive", "field_spike", "auroc"])),
            "predictive_tail_pulse_dropout_auroc": summarise(ex(["trace_breakdown_tail_predictive", "pulse_dropout", "auroc"])),
            "predictive_tail_readout_burst_auroc": summarise(ex(["trace_breakdown_tail_predictive", "readout_burst", "auroc"])),
        },
        "per_seed": per_seed,
    }

    args.summary_json.write_text(json.dumps(engine.to_jsonable(summary), indent=2))
    print(f"\nSaved summary to {args.summary_json}")
    print("\nKey predictive AUROC means:")
    for key, stats in summary["aggregate"].items():
        if key.endswith("_auroc"):
            print(
                f"  {key}: mean={stats['mean']:.4f} "
                f"std={stats['std']:.4f} "
                f"range=[{stats['min']:.4f}, {stats['max']:.4f}]"
            )


if __name__ == "__main__":
    main()