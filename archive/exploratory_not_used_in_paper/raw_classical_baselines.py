from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from sklearn.neural_network import MLPRegressor
    SKLEARN_MLP_AVAILABLE = True
except Exception:
    MLPRegressor = None
    SKLEARN_MLP_AVAILABLE = False


def load_engine(module_path: Path):
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load engine from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def flatten_window_list(windows: List[Dict[str, Any]]) -> np.ndarray:
    return np.stack(
        [np.asarray(w["window"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )


def extract_targets(
    windows: List[Dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    y_levels = np.stack(
        [np.asarray(w["target_levels"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )
    y_deltas = np.stack(
        [np.asarray(w["target_deltas"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )
    return y_levels, y_deltas


class GenericPredictiveDetector:
    """
    Classical predictive detector matching the v42 scoring style:
    - fit one model for future levels
    - fit one model for future deltas
    - whiten residuals by train residual std
    - combine level and delta errors with delta_mix
    """

    def __init__(
        self,
        level_model: Any,
        delta_model: Any,
        mode: str = "both",
        delta_mix: float = 0.65,
    ):
        if mode not in {"level", "delta", "both"}:
            raise ValueError("mode must be one of {'level', 'delta', 'both'}")
        self.level_model = level_model
        self.delta_model = delta_model
        self.mode = mode
        self.delta_mix = float(delta_mix)

        self.level_scale: Optional[np.ndarray] = None
        self.delta_scale: Optional[np.ndarray] = None

    def fit(
        self,
        x: np.ndarray,
        y_level: np.ndarray,
        y_delta: np.ndarray,
    ) -> "GenericPredictiveDetector":
        x = np.asarray(x, dtype=np.float64)
        y_level = np.asarray(y_level, dtype=np.float64)
        y_delta = np.asarray(y_delta, dtype=np.float64)

        if self.mode in {"level", "both"}:
            self.level_model.fit(x, y_level)
            resid = self.level_model.predict(x) - y_level
            scale = np.std(resid, axis=0)
            self.level_scale = np.where(scale < 1e-6, 1.0, scale)

        if self.mode in {"delta", "both"}:
            self.delta_model.fit(x, y_delta)
            resid = self.delta_model.predict(x) - y_delta
            scale = np.std(resid, axis=0)
            self.delta_scale = np.where(scale < 1e-6, 1.0, scale)

        return self

    def score_samples(
        self,
        x: np.ndarray,
        y_level: np.ndarray,
        y_delta: np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y_level = np.asarray(y_level, dtype=np.float64)
        y_delta = np.asarray(y_delta, dtype=np.float64)

        parts = []
        weights = []

        if self.mode in {"level", "both"}:
            if self.level_scale is None:
                raise RuntimeError("Level model not fit.")
            resid = (self.level_model.predict(x) - y_level) / self.level_scale
            parts.append(np.mean(resid ** 2, axis=1))
            weights.append(1.0 if self.mode == "level" else (1.0 - self.delta_mix))

        if self.mode in {"delta", "both"}:
            if self.delta_scale is None:
                raise RuntimeError("Delta model not fit.")
            resid = (self.delta_model.predict(x) - y_delta) / self.delta_scale
            parts.append(np.mean(resid ** 2, axis=1))
            weights.append(1.0 if self.mode == "delta" else self.delta_mix)

        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / np.maximum(weights.sum(), 1e-12)

        score = np.zeros(x.shape[0], dtype=np.float64)
        for w, p in zip(weights, parts):
            score += w * p
        return score


class MLPRidgeLike:
    """
    Wrapper around sklearn MLPRegressor using multi-output regression directly.
    """

    def __init__(self, random_state: int):
        if not SKLEARN_MLP_AVAILABLE:
            raise RuntimeError("scikit-learn MLPRegressor is not available.")
        self.model = MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            batch_size=64,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=random_state,
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MLPRidgeLike":
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


def print_metric_block(title: str, metrics: Dict[str, Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    for name, vals in metrics.items():
        print(
            f"{name:>20s} | "
            f"AUROC={vals['auroc']:.4f} | "
            f"AUPRC={vals['auprc']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classical raw-observable baselines for qrydberg_qpr_reservoir_v42.py"
    )
    parser.add_argument("--engine-path", type=Path, default=Path("./qrydberg_qpr_reservoir_v42.py"))
    parser.add_argument("--save-json", type=Path, default=Path("./raw_classical_baselines_v42.json"))
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--no-progress", action="store_true")

    # trace config
    parser.add_argument("--num-sites", type=int, default=6)
    parser.add_argument("--num-steps", type=int, default=18)
    parser.add_argument("--dt", type=float, default=0.08)
    parser.add_argument("--omega-start", type=float, default=1.0)
    parser.add_argument("--omega-end", type=float, default=1.0)
    parser.add_argument("--delta-start", type=float, default=-1.8)
    parser.add_argument("--delta-end", type=float, default=1.8)
    parser.add_argument("--c6", type=float, default=5.0)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--readout-error-p", type=float, default=0.01)
    parser.add_argument("--measurement-loss-p", type=float, default=0.0)

    # reservoir config
    parser.add_argument("--n-in", type=int, default=3)
    parser.add_argument("--n-out", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.20)
    parser.add_argument("--input-scale", type=float, default=0.90)
    parser.add_argument("--output-drive", type=float, default=1.10)
    parser.add_argument("--output-detuning", type=float, default=0.50)
    parser.add_argument("--coupling-scale", type=float, default=0.90)

    # window config
    parser.add_argument("--window-length", type=int, default=10)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--horizons", type=str, default="1,2")
    parser.add_argument("--disable-window-deltas", action="store_true")

    # experiment config
    parser.add_argument("--num-train-normal-traces", type=int, default=60)
    parser.add_argument("--num-test-normal-traces", type=int, default=30)
    parser.add_argument("--num-test-anomalous-traces-per-type", type=int, default=20)
    parser.add_argument(
        "--anomaly-types",
        type=str,
        default="drift,field_spike,pulse_dropout,atom_loss,readout_burst",
    )
    parser.add_argument("--anomaly-severity", type=str, default="strong")
    parser.add_argument("--ridge-alpha", type=float, default=1e-2)
    parser.add_argument("--smooth-width", type=int, default=3)
    parser.add_argument("--trace-topk", type=int, default=3)
    parser.add_argument("--tail-fraction", type=float, default=0.4)
    parser.add_argument("--delta-mix", type=float, default=0.65)
    parser.add_argument("--score-tail-boost", type=float, default=0.20)
    parser.add_argument("--score-cusum-boost", type=float, default=0.20)
    parser.add_argument("--score-center-quantile", type=float, default=0.90)

    args = parser.parse_args()

    engine = load_engine(args.engine_path)

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())
    anomaly_types = tuple(x.strip() for x in args.anomaly_types.split(",") if x.strip())

    trace_cfg = engine.TraceSimConfig(
        num_sites=args.num_sites,
        num_steps=args.num_steps,
        dt=args.dt,
        omega_start=args.omega_start,
        omega_end=args.omega_end,
        delta_start=args.delta_start,
        delta_end=args.delta_end,
        c6=args.c6,
        shots=args.shots,
        readout_error_p=args.readout_error_p,
        measurement_loss_p=args.measurement_loss_p,
        device="cpu",
    )

    reservoir_cfg = engine.ReservoirConfig(
        n_in=args.n_in,
        n_out=args.n_out,
        tau=args.tau,
        input_scale=args.input_scale,
        output_drive=args.output_drive,
        output_detuning=args.output_detuning,
        coupling_scale=args.coupling_scale,
        device="cpu",
        seed=args.seed + 4,
    )

    window_cfg = engine.WindowConfig(
        length=args.window_length,
        stride=args.window_stride,
        horizons=horizons,
        append_deltas=not args.disable_window_deltas,
    )

    exp_cfg = engine.ExperimentConfig(
        num_train_normal_traces=args.num_train_normal_traces,
        num_test_normal_traces=args.num_test_normal_traces,
        num_test_anomalous_traces_per_type=args.num_test_anomalous_traces_per_type,
        anomaly_types=anomaly_types,
        anomaly_severity=args.anomaly_severity,
        ridge_alpha=args.ridge_alpha,
        smooth_width=args.smooth_width,
        trace_topk=args.trace_topk,
        tail_fraction=args.tail_fraction,
        delta_mix=args.delta_mix,
        score_tail_boost=args.score_tail_boost,
        score_cusum_boost=args.score_cusum_boost,
        score_center_quantile=args.score_center_quantile,
        predict_mode="both",
        seed=args.seed,
        show_progress=not args.no_progress,
    )

    # ------------------------------------------------------------
    # Generate synthetic traces exactly the same way as v42
    # ------------------------------------------------------------
    train_traces = engine.build_normal_traces(
        exp_cfg.num_train_normal_traces, trace_cfg, exp_cfg.seed, exp_cfg.show_progress
    )
    test_normal_traces = engine.build_normal_traces(
        exp_cfg.num_test_normal_traces, trace_cfg, exp_cfg.seed + 1, exp_cfg.show_progress
    )
    test_anom_traces = engine.build_anomalous_traces(
        exp_cfg.num_test_anomalous_traces_per_type,
        exp_cfg.anomaly_types,
        exp_cfg.anomaly_severity,
        trace_cfg,
        exp_cfg.seed + 2,
        exp_cfg.show_progress,
    )
    test_traces = test_normal_traces + test_anom_traces

    train_windows, test_windows = engine.prepare_window_sets(train_traces, test_traces, window_cfg)
    if not train_windows or not test_windows:
        raise RuntimeError("No windows were produced. Check num_steps / window length / horizons.")

    labels_w = np.asarray([w["label"] for w in test_windows], dtype=np.int64)
    trace_ids_w = np.asarray([w["trace_id"] for w in test_windows], dtype=np.int64)
    anomaly_types_w = np.asarray([w["anomaly_type"] for w in test_windows])
    criticality_w = np.asarray([w["criticality_proxy"] for w in test_windows], dtype=np.float64)

    y_train_levels, y_train_deltas = extract_targets(train_windows)
    y_test_levels, y_test_deltas = extract_targets(test_windows)

    y_level_scaler = engine.Standardizer().fit(y_train_levels)
    y_delta_scaler = engine.Standardizer().fit(y_train_deltas)

    y_train_levels_s = y_level_scaler.transform(y_train_levels)
    y_test_levels_s = y_level_scaler.transform(y_test_levels)
    y_train_deltas_s = y_delta_scaler.transform(y_train_deltas)
    y_test_deltas_s = y_delta_scaler.transform(y_test_deltas)

    # ------------------------------------------------------------
    # 1) Reservoir predictive model (current method)
    # ------------------------------------------------------------
    x_train_windows = np.stack([w["window"] for w in train_windows], axis=0)
    x_train_flat_steps = x_train_windows.reshape(-1, x_train_windows.shape[-1])
    input_scaler_steps = engine.Standardizer().fit(x_train_flat_steps)

    train_window_arrays = [
        input_scaler_steps.transform(np.asarray(w["window"], dtype=np.float32))
        for w in train_windows
    ]
    test_window_arrays = [
        input_scaler_steps.transform(np.asarray(w["window"], dtype=np.float32))
        for w in test_windows
    ]

    reservoir = engine.QPStructuredReservoir(reservoir_cfg, input_dim=x_train_windows.shape[-1])
    f_train = reservoir.batch_features(
        train_window_arrays, exp_cfg.show_progress, "Train reservoir features"
    )
    f_test = reservoir.batch_features(
        test_window_arrays, exp_cfg.show_progress, "Test reservoir features"
    )

    feat_scaler = engine.Standardizer().fit(f_train)
    f_train_s = feat_scaler.transform(f_train)
    f_test_s = feat_scaler.transform(f_test)

    reservoir_detector = engine.MultiHorizonPredictiveDetector(
        alpha=exp_cfg.ridge_alpha,
        mode="both",
        delta_mix=exp_cfg.delta_mix,
    ).fit(f_train_s, y_train_levels_s, y_train_deltas_s)

    reservoir_train_scores = reservoir_detector.score_samples(f_train_s, y_train_levels_s, y_train_deltas_s)
    reservoir_test_scores = reservoir_detector.score_samples(f_test_s, y_test_levels_s, y_test_deltas_s)
    reservoir_test_scores = engine.moving_average_by_trace(reservoir_test_scores, trace_ids_w, exp_cfg.smooth_width)
    reservoir_test_scores = engine.refine_predictive_scores(
        reservoir_train_scores,
        reservoir_test_scores,
        trace_ids_w,
        tail_fraction=exp_cfg.tail_fraction,
        tail_boost=exp_cfg.score_tail_boost,
        cusum_boost=exp_cfg.score_cusum_boost,
        center_quantile=exp_cfg.score_center_quantile,
    )

    # ------------------------------------------------------------
    # 2) Raw-window ridge baseline
    # ------------------------------------------------------------
    x_train_raw = flatten_window_list(train_windows)
    x_test_raw = flatten_window_list(test_windows)
    raw_scaler = engine.Standardizer().fit(x_train_raw)

    x_train_raw_s = raw_scaler.transform(x_train_raw)
    x_test_raw_s = raw_scaler.transform(x_test_raw)

    raw_ridge_detector = engine.MultiHorizonPredictiveDetector(
        alpha=exp_cfg.ridge_alpha,
        mode="both",
        delta_mix=exp_cfg.delta_mix,
    ).fit(x_train_raw_s, y_train_levels_s, y_train_deltas_s)

    raw_ridge_train_scores = raw_ridge_detector.score_samples(
        x_train_raw_s, y_train_levels_s, y_train_deltas_s
    )
    raw_ridge_test_scores = raw_ridge_detector.score_samples(
        x_test_raw_s, y_test_levels_s, y_test_deltas_s
    )
    raw_ridge_test_scores = engine.moving_average_by_trace(raw_ridge_test_scores, trace_ids_w, exp_cfg.smooth_width)
    raw_ridge_test_scores = engine.refine_predictive_scores(
        raw_ridge_train_scores,
        raw_ridge_test_scores,
        trace_ids_w,
        tail_fraction=exp_cfg.tail_fraction,
        tail_boost=exp_cfg.score_tail_boost,
        cusum_boost=exp_cfg.score_cusum_boost,
        center_quantile=exp_cfg.score_center_quantile,
    )

    # ------------------------------------------------------------
    # 3) Raw-window nonlinear MLP baseline
    # ------------------------------------------------------------
    if not SKLEARN_MLP_AVAILABLE:
        raise RuntimeError("scikit-learn MLPRegressor is not available in this environment.")

    raw_mlp_detector = GenericPredictiveDetector(
        level_model=MLPRidgeLike(random_state=args.seed + 10),
        delta_model=MLPRidgeLike(random_state=args.seed + 11),
        mode="both",
        delta_mix=exp_cfg.delta_mix,
    ).fit(x_train_raw_s, y_train_levels_s, y_train_deltas_s)

    raw_mlp_train_scores = raw_mlp_detector.score_samples(
        x_train_raw_s, y_train_levels_s, y_train_deltas_s
    )
    raw_mlp_test_scores = raw_mlp_detector.score_samples(
        x_test_raw_s, y_test_levels_s, y_test_deltas_s
    )
    raw_mlp_test_scores = engine.moving_average_by_trace(raw_mlp_test_scores, trace_ids_w, exp_cfg.smooth_width)
    raw_mlp_test_scores = engine.refine_predictive_scores(
        raw_mlp_train_scores,
        raw_mlp_test_scores,
        trace_ids_w,
        tail_fraction=exp_cfg.tail_fraction,
        tail_boost=exp_cfg.score_tail_boost,
        cusum_boost=exp_cfg.score_cusum_boost,
        center_quantile=exp_cfg.score_center_quantile,
    )

    # ------------------------------------------------------------
    # Collect metrics
    # ------------------------------------------------------------
    train_scores_by_model = {
        "reservoir_predictive": reservoir_train_scores,
        "raw_ridge": raw_ridge_train_scores,
        "raw_mlp": raw_mlp_train_scores,
    }
    window_scores = {
        "reservoir_predictive": reservoir_test_scores,
        "raw_ridge": raw_ridge_test_scores,
        "raw_mlp": raw_mlp_test_scores,
    }

    window_metrics: Dict[str, Dict[str, float]] = {}
    window_breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, scores in window_scores.items():
        window_metrics[name] = engine.compute_metrics(labels_w, scores)
        window_breakdown[name] = engine.breakdown_binary_against_normal(labels_w, scores, anomaly_types_w)

    agg_methods = ["max", "topk_mean", "tail_mean", "cusum_max"]
    trace_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    trace_breakdown: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    trace_criticality_metrics: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for agg_method in agg_methods:
        trace_metrics[agg_method] = {}
        trace_breakdown[agg_method] = {}
        trace_criticality_metrics[agg_method] = {}

        for name, scores in window_scores.items():
            score_center = float(np.quantile(train_scores_by_model[name], exp_cfg.score_center_quantile))
            agg = engine.aggregate_trace_scores(
                labels=labels_w,
                scores=scores,
                trace_ids=trace_ids_w,
                anomaly_types=anomaly_types_w,
                criticality=criticality_w,
                method=agg_method,
                topk=exp_cfg.trace_topk,
                tail_fraction=exp_cfg.tail_fraction,
                score_center=score_center,
            )
            trace_metrics[agg_method][name] = engine.compute_metrics(agg["labels"], agg["scores"])
            trace_breakdown[agg_method][name] = engine.breakdown_binary_against_normal(
                agg["labels"], agg["scores"], agg["anomaly_types"]
            )
            trace_criticality_metrics[agg_method][name] = engine.criticality_breakdown(
                agg["labels"], agg["scores"], agg["criticality"]
            )

    out = {
        "configs": {
            "trace": asdict(trace_cfg),
            "reservoir": asdict(reservoir_cfg),
            "window": asdict(window_cfg),
            "experiment": asdict(exp_cfg),
        },
        "feature_dimensions": {
            "reservoir_feature_dim": int(f_train.shape[1]),
            "raw_window_feature_dim": int(x_train_raw_s.shape[1]),
        },
        "window_metrics": window_metrics,
        "window_breakdown": window_breakdown,
        "trace_metrics": trace_metrics,
        "trace_breakdown": trace_breakdown,
        "trace_criticality_metrics": trace_criticality_metrics,
        "positive_prevalence": {
            "trace": float(sum(int(t["is_anomalous"]) for t in test_traces) / max(1, len(test_traces))),
            "window": float(labels_w.mean()),
        },
    }

    args.save_json.write_text(json.dumps(to_jsonable(out), indent=2))
    print(f"\nSaved: {args.save_json.resolve()}")

    print_metric_block("Window-level overall", out["window_metrics"])
    for agg_method in agg_methods:
        print_metric_block(f"Trace-level overall ({agg_method})", out["trace_metrics"][agg_method])


if __name__ == "__main__":
    main()