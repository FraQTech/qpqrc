from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def load_engine(engine_path: Path):
    spec = importlib.util.spec_from_file_location(engine_path.stem, engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import engine from {engine_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def extract_nested_zip(dataset_zip: Path, workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    outer_dir = workdir / "outer"
    inner_dir = workdir / "inner"
    fig7_dir = workdir / "fig7"
    fig12_dir = workdir / "fig12"
    for d in [outer_dir, inner_dir, fig7_dir, fig12_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(dataset_zip, "r") as zf:
        zf.extractall(outer_dir)

    inner_zips = list(outer_dir.glob("*.zip"))
    if not inner_zips:
        raise RuntimeError("No inner zip found in dataset archive.")
    with zipfile.ZipFile(inner_zips[0], "r") as zf:
        zf.extractall(inner_dir)

    fig7_zip = next(inner_dir.rglob("Fig7.zip"), None)
    fig12_zip = next(inner_dir.rglob("Fig12.zip"), None)
    if fig7_zip is None or fig12_zip is None:
        raise RuntimeError("Could not find Fig7.zip and Fig12.zip inside nested archive.")

    with zipfile.ZipFile(fig7_zip, "r") as zf:
        zf.extractall(fig7_dir)
    with zipfile.ZipFile(fig12_zip, "r") as zf:
        zf.extractall(fig12_dir)
    return workdir


def parse_dictionary_data(path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    lines = path.read_text().splitlines()
    for line in lines[1:]:
        if "\t" not in line:
            continue
        k, v = line.split("\t", 1)
        v = v.strip()
        try:
            if "." in v or "e" in v.lower():
                out[k] = float(v)
            else:
                out[k] = int(v)
        except Exception:
            out[k] = v
    return out


def read_countdict(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    bitstrings: List[np.ndarray] = []
    counts: List[int] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        bs, ct = line.split()
        bitstrings.append(np.fromiter((1 if ch == "1" else 0 for ch in bs.strip()), dtype=np.int8))
        counts.append(int(ct))
    if not bitstrings:
        raise RuntimeError(f"Empty countdict: {path}")
    arr = np.stack(bitstrings, axis=0).astype(np.float32)
    cnt = np.asarray(counts, dtype=np.int64)
    return arr, cnt


def observables_from_weighted_samples(samples: np.ndarray, weights: np.ndarray, structure_k: float = math.pi) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.maximum(weights.sum(), 1e-12)
    n_sites = samples.shape[1]

    per_shot_nbar = samples.mean(axis=1)
    nbar = float(np.sum(weights * per_shot_nbar))

    phase = np.exp(1j * structure_k * np.arange(n_sites))
    amps = (samples * phase[None, :]).sum(axis=1) / float(n_sites)
    structure = float(np.sum(weights * (np.abs(amps) ** 2)).real)

    def corr_at(distance: int) -> float:
        if n_sites <= distance:
            return 0.0
        vals = []
        for i in range(n_sites - distance):
            vals.append(samples[:, i] * samples[:, i + distance])
        pair_mean = np.mean(np.stack(vals, axis=1), axis=1)
        return float(np.sum(weights * pair_mean))

    c1 = corr_at(1)
    c2 = corr_at(2)
    return np.asarray([nbar, structure, c1, c2], dtype=np.float32)


def bootstrap_trace_from_countdict(
    samples: np.ndarray,
    counts: np.ndarray,
    trace_len: int,
    block_shots: int,
    rng: np.random.Generator,
    structure_k: float = math.pi,
) -> np.ndarray:
    probs = counts.astype(np.float64) / np.maximum(counts.sum(), 1)
    x = []
    for _ in range(trace_len):
        block_counts = rng.multinomial(block_shots, probs)
        x.append(observables_from_weighted_samples(samples, block_counts, structure_k=structure_k))
    return np.stack(x, axis=0)


def discover_records(extracted_root: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    # Fig12 postcard folder: countdict + dictionary_data + results.json
    for p in sorted((extracted_root / "fig12").rglob("*_Aquila_initstate_corrected_countdict")):
        stem = p.name.replace("_Aquila_initstate_corrected_countdict", "")
        meta_path = p.with_name(f"{stem}_dictionary_data")
        meta = parse_dictionary_data(meta_path) if meta_path.exists() else {}
        records.append(
            {
                "source": "fig12",
                "id": stem,
                "countdict_path": p,
                "metadata": meta,
            }
        )

    # Fig7 shot variation folder
    for p in sorted((extracted_root / "fig7").rglob("*_Aquila_initstate_corrected_countdict_shot*")):
        m = re.search(r"shot(\d+)$", p.name)
        shots = int(m.group(1)) if m else None
        m2 = re.search(r"L(\d+)", str(p.parent))
        L = int(m2.group(1)) if m2 else None
        records.append(
            {
                "source": "fig7",
                "id": p.name,
                "countdict_path": p,
                "metadata": {"L": L, "myshots": shots},
            }
        )
    return records


def build_real_traces(records: Sequence[Dict[str, Any]], trace_len: int, block_shots: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    traces: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        samples, counts = read_countdict(Path(rec["countdict_path"]))
        x = bootstrap_trace_from_countdict(samples, counts, trace_len=trace_len, block_shots=block_shots, rng=rng)
        criticality_proxy = float(np.max(np.abs(np.diff(x[:, 1])))) if len(x) > 1 else 0.0
        traces.append(
            {
                "x": x,
                "point_labels": np.zeros(len(x), dtype=np.int64),
                "is_anomalous": 0,
                "anomaly": None,
                "criticality_proxy": criticality_proxy,
                "record_index": i,
                "record": rec,
            }
        )
    return traces


def score_traces_with_engine(engine, train_traces, eval_traces, trace_cfg, reservoir_cfg, window_cfg, exp_cfg):
    train_windows, eval_windows = engine.prepare_window_sets(train_traces, eval_traces, window_cfg)
    if not train_windows or not eval_windows:
        raise RuntimeError("No windows produced. Increase trace length or reduce window length / horizons.")

    x_train_windows = np.stack([w["window"] for w in train_windows], axis=0)
    x_train_flat = x_train_windows.reshape(-1, x_train_windows.shape[-1])
    input_scaler = engine.Standardizer().fit(x_train_flat)

    y_train_levels = np.stack([w["target_levels"].reshape(-1) for w in train_windows], axis=0)
    y_train_deltas = np.stack([w["target_deltas"].reshape(-1) for w in train_windows], axis=0)
    y_train_level_scaler = engine.Standardizer().fit(y_train_levels)
    y_train_delta_scaler = engine.Standardizer().fit(y_train_deltas)

    train_window_arrays = [input_scaler.transform(np.asarray(w["window"], dtype=np.float32)) for w in train_windows]
    eval_window_arrays = [input_scaler.transform(np.asarray(w["window"], dtype=np.float32)) for w in eval_windows]

    y_train_levels_scaled = y_train_level_scaler.transform(y_train_levels)
    y_train_deltas_scaled = y_train_delta_scaler.transform(y_train_deltas)
    y_eval_levels_scaled = y_train_level_scaler.transform(np.stack([w["target_levels"].reshape(-1) for w in eval_windows], axis=0))
    y_eval_deltas_scaled = y_train_delta_scaler.transform(np.stack([w["target_deltas"].reshape(-1) for w in eval_windows], axis=0))

    reservoir = engine.QPStructuredReservoir(reservoir_cfg, input_dim=x_train_windows.shape[-1])
    f_train = reservoir.batch_features(train_window_arrays, show_progress=False, desc="train")
    f_eval = reservoir.batch_features(eval_window_arrays, show_progress=False, desc="eval")

    feat_scaler = engine.Standardizer().fit(f_train)
    f_train_scaled = feat_scaler.transform(f_train)
    f_eval_scaled = feat_scaler.transform(f_eval)

    predictor = engine.MultiHorizonPredictiveDetector(
        alpha=exp_cfg.ridge_alpha,
        mode=exp_cfg.predict_mode,
        delta_mix=exp_cfg.delta_mix,
    ).fit(f_train_scaled, y_train_levels_scaled, y_train_deltas_scaled)

    pred_train_scores = predictor.score_samples(f_train_scaled, y_train_levels_scaled, y_train_deltas_scaled)
    pred_eval_scores = predictor.score_samples(f_eval_scaled, y_eval_levels_scaled, y_eval_deltas_scaled)

    eval_trace_ids = np.asarray([w["trace_id"] for w in eval_windows], dtype=np.int64)
    eval_criticality = np.asarray([w["criticality_proxy"] for w in eval_windows], dtype=np.float64)
    eval_types = np.asarray([w.get("anomaly_type", "real") for w in eval_windows])
    eval_labels = np.asarray([w.get("label", 0) for w in eval_windows], dtype=np.int64)

    pred_eval_scores = engine.moving_average_by_trace(pred_eval_scores, eval_trace_ids, exp_cfg.smooth_width)
    pred_eval_scores = engine.refine_predictive_scores(
        pred_train_scores,
        pred_eval_scores,
        eval_trace_ids,
        tail_fraction=exp_cfg.tail_fraction,
        tail_boost=exp_cfg.score_tail_boost,
        cusum_boost=exp_cfg.score_cusum_boost,
        center_quantile=exp_cfg.score_center_quantile,
    )

    detectors = {
        "gaussian": engine.GaussianOneClass().fit(f_train_scaled),
        "pca_mahalanobis": engine.PCAMahalanobis(var_explained=exp_cfg.pca_var_explained).fit(f_train_scaled),
    }
    if getattr(engine, "SKLEARN_AVAILABLE", False):
        detectors["iforest"] = engine.IsolationForestWrapper(exp_cfg.iforest_contamination, exp_cfg.seed).fit(f_train_scaled)
        detectors["ocsvm"] = engine.OneClassSVMWrapper(exp_cfg.ocsvm_nu, exp_cfg.ocsvm_gamma).fit(f_train_scaled)

    train_scores_by_model = {"predictive": pred_train_scores}
    eval_scores_by_model = {"predictive": pred_eval_scores}
    for name, det in detectors.items():
        train_scores_by_model[name] = det.score_samples(f_train_scaled)
        s = det.score_samples(f_eval_scaled)
        s = engine.moving_average_by_trace(s, eval_trace_ids, exp_cfg.smooth_width)
        eval_scores_by_model[name] = s

    trace_scores = {}
    for agg_method in ["max", "tail_mean", "cusum_max"]:
        trace_scores[agg_method] = {}
        for name, scores in eval_scores_by_model.items():
            score_center = float(np.quantile(train_scores_by_model[name], exp_cfg.score_center_quantile))
            agg = engine.aggregate_trace_scores(
                labels=eval_labels,
                scores=scores,
                trace_ids=eval_trace_ids,
                anomaly_types=eval_types,
                criticality=eval_criticality,
                method=agg_method,
                topk=exp_cfg.trace_topk,
                tail_fraction=exp_cfg.tail_fraction,
                score_center=score_center,
            )
            trace_scores[agg_method][name] = agg

    return {
        "window_scores": eval_scores_by_model,
        "trace_scores": trace_scores,
        "feature_dim": int(f_train.shape[1]),
    }


def percentile_against_reference(value: float, ref: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    return float(100.0 * np.mean(ref <= value))


def main() -> None:
    parser = argparse.ArgumentParser(description="Process the Zenodo Aquila dataset with the qrydberg v42 model.")
    parser.add_argument("--dataset-zip", type=Path, required=True)
    parser.add_argument("--engine-path", type=Path, default=Path("./src/qpqrc_engine.py"))
    parser.add_argument("--workdir", type=Path, default=Path("./results/aquila_transfer_work"))
    parser.add_argument("--save-json", type=Path, default=Path("./results/aquila_transfer_results.json"))
    parser.add_argument("--trace-len", type=int, default=12, help="Bootstrap pseudo-trace length per experimental file.")
    parser.add_argument("--block-shots", type=int, default=100, help="Bootstrap shots per pseudo-trace step.")
    parser.add_argument("--num-train-normal-traces", type=int, default=60)
    parser.add_argument("--num-calib-normal-traces", type=int, default=20, help="Synthetic normal traces for percentile calibration.")
    parser.add_argument("--window-length", type=int, default=4)
    parser.add_argument("--horizons", type=str, default="1,2")
    parser.add_argument("--delta-mix", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    engine = load_engine(args.engine_path)
    extracted = extract_nested_zip(args.dataset_zip, args.workdir)
    records = discover_records(extracted)
    if not records:
        raise RuntimeError("No countdict records discovered in extracted dataset.")

    real_traces = build_real_traces(records, trace_len=args.trace_len, block_shots=args.block_shots, seed=args.seed)

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    trace_cfg = engine.TraceSimConfig(num_steps=args.trace_len, device="cpu")
    reservoir_cfg = engine.ReservoirConfig(n_in=3, n_out=5, device="cpu", seed=args.seed + 4)
    window_cfg = engine.WindowConfig(length=args.window_length, stride=1, horizons=horizons, append_deltas=True)
    exp_cfg = engine.ExperimentConfig(
        num_train_normal_traces=args.num_train_normal_traces,
        num_test_normal_traces=0,
        num_test_anomalous_traces_per_type=0,
        anomaly_types=("drift", "field_spike", "pulse_dropout", "atom_loss", "readout_burst"),
        anomaly_severity="strong",
        predict_mode="both",
        delta_mix=args.delta_mix,
        seed=args.seed,
        show_progress=False,
    )

    train_traces = engine.build_normal_traces(args.num_train_normal_traces, trace_cfg, args.seed, False)
    calib_normal_traces = engine.build_normal_traces(args.num_calib_normal_traces, trace_cfg, args.seed + 1, False)

    scored_real = score_traces_with_engine(engine, train_traces, real_traces, trace_cfg, reservoir_cfg, window_cfg, exp_cfg)
    scored_calib = score_traces_with_engine(engine, train_traces, calib_normal_traces, trace_cfg, reservoir_cfg, window_cfg, exp_cfg)

    calib_tail_pred = np.asarray(scored_calib["trace_scores"]["tail_mean"]["predictive"]["scores"], dtype=np.float64)
    calib_max_pred = np.asarray(scored_calib["trace_scores"]["max"]["predictive"]["scores"], dtype=np.float64)
    calib_cusum_pred = np.asarray(scored_calib["trace_scores"]["cusum_max"]["predictive"]["scores"], dtype=np.float64)

    real_tail = np.asarray(scored_real["trace_scores"]["tail_mean"]["predictive"]["scores"], dtype=np.float64)
    real_max = np.asarray(scored_real["trace_scores"]["max"]["predictive"]["scores"], dtype=np.float64)
    real_cusum = np.asarray(scored_real["trace_scores"]["cusum_max"]["predictive"]["scores"], dtype=np.float64)

    ranked_rows: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        meta = rec["metadata"]
        row = {
            "rank_key_predictive_tail_mean": float(real_tail[i]),
            "source": rec["source"],
            "id": rec["id"],
            "L": meta.get("L"),
            "myshots": meta.get("myshots"),
            "Rb_by_a": meta.get("Rb_by_a"),
            "delta_by_omega": meta.get("delta_by_omega"),
            "predictive_tail_mean_score": float(real_tail[i]),
            "predictive_tail_mean_percentile_vs_synth_normal": percentile_against_reference(real_tail[i], calib_tail_pred),
            "predictive_max_score": float(real_max[i]),
            "predictive_max_percentile_vs_synth_normal": percentile_against_reference(real_max[i], calib_max_pred),
            "predictive_cusum_score": float(real_cusum[i]),
            "predictive_cusum_percentile_vs_synth_normal": percentile_against_reference(real_cusum[i], calib_cusum_pred),
        }
        ranked_rows.append(row)

    ranked_rows.sort(key=lambda r: r["predictive_tail_mean_score"], reverse=True)

    out = {
        "dataset_zip": str(args.dataset_zip),
        "engine_path": str(args.engine_path),
        "config": {
            "trace_len": args.trace_len,
            "block_shots": args.block_shots,
            "num_train_normal_traces": args.num_train_normal_traces,
            "num_calib_normal_traces": args.num_calib_normal_traces,
            "window_length": args.window_length,
            "horizons": list(horizons),
            "delta_mix": args.delta_mix,
            "seed": args.seed,
        },
        "num_real_traces": len(real_traces),
        "feature_dim": scored_real["feature_dim"],
        "records_ranked_by_predictive_tail_mean": ranked_rows,
    }

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(engine.to_jsonable(out), indent=2), encoding="utf-8")

    print(f"Processed {len(real_traces)} experimental files.")
    print(f"Feature dimension: {scored_real['feature_dim']}")
    print("\nTop real-data traces by predictive tail-mean score:")
    for row in ranked_rows[:10]:
        print(
            f"{row['source']:>5s} | {str(row['id']):>30s} | "
            f"L={row['L']} | shots={row['myshots']} | Rb/a={row['Rb_by_a']} | "
            f"tail={row['predictive_tail_mean_score']:.4f} | "
            f"pct_vs_synth={row['predictive_tail_mean_percentile_vs_synth_normal']:.1f}"
        )
    print(f"\nSaved JSON to {args.save_json}")


if __name__ == "__main__":
    main()
