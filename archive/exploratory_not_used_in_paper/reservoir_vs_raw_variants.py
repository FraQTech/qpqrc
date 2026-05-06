
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def flatten_windows(windows: List[Dict[str, Any]]) -> np.ndarray:
    return np.stack(
        [np.asarray(w["window"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )


def extract_targets(windows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    y_levels = np.stack(
        [np.asarray(w["target_levels"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )
    y_deltas = np.stack(
        [np.asarray(w["target_deltas"], dtype=np.float32).reshape(-1) for w in windows],
        axis=0,
    )
    return y_levels, y_deltas


class MLPRegressorWrapper:
    def __init__(self, random_state: int, hidden_sizes: Tuple[int, ...] = (128, 64)):
        if not SKLEARN_MLP_AVAILABLE:
            raise RuntimeError("scikit-learn MLPRegressor is not available.")
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_sizes,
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

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MLPRegressorWrapper":
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


class GenericPredictiveDetector:
    """
    Predict future levels and deltas, then score by either:
    - diagonal whitened residual energy
    - Mahalanobis distance in concatenated residual space
    """

    def __init__(
        self,
        level_model: Any,
        delta_model: Any,
        mode: str = "both",
        delta_mix: float = 0.65,
        residual_score: str = "diag",
        eps: float = 1e-5,
    ):
        if mode not in {"level", "delta", "both"}:
            raise ValueError("mode must be one of {'level','delta','both'}")
        if residual_score not in {"diag", "mahal"}:
            raise ValueError("residual_score must be one of {'diag','mahal'}")
        self.level_model = level_model
        self.delta_model = delta_model
        self.mode = mode
        self.delta_mix = float(delta_mix)
        self.residual_score = residual_score
        self.eps = float(eps)

        self.level_scale: Optional[np.ndarray] = None
        self.delta_scale: Optional[np.ndarray] = None
        self.mu_resid: Optional[np.ndarray] = None
        self.inv_cov_resid: Optional[np.ndarray] = None

    def _weights(self) -> Tuple[float, float]:
        if self.mode == "level":
            return 1.0, 0.0
        if self.mode == "delta":
            return 0.0, 1.0
        return max(1e-6, 1.0 - self.delta_mix), max(1e-6, self.delta_mix)

    def _build_residual_matrix(
        self,
        x: np.ndarray,
        y_level: np.ndarray,
        y_delta: np.ndarray,
    ) -> np.ndarray:
        parts = []
        w_level, w_delta = self._weights()
        if self.mode in {"level", "both"}:
            if self.level_scale is None:
                raise RuntimeError("Level scale not fit.")
            pred = self.level_model.predict(x)
            resid = (pred - y_level) / self.level_scale
            parts.append(np.sqrt(w_level) * resid)
        if self.mode in {"delta", "both"}:
            if self.delta_scale is None:
                raise RuntimeError("Delta scale not fit.")
            pred = self.delta_model.predict(x)
            resid = (pred - y_delta) / self.delta_scale
            parts.append(np.sqrt(w_delta) * resid)
        if not parts:
            raise RuntimeError("No residual parts available.")
        return np.concatenate(parts, axis=1)

    def fit(self, x: np.ndarray, y_level: np.ndarray, y_delta: np.ndarray) -> "GenericPredictiveDetector":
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

        if self.residual_score == "mahal":
            r = self._build_residual_matrix(x, y_level, y_delta)
            self.mu_resid = r.mean(axis=0)
            cov = np.cov(r.T)
            if cov.ndim == 0:
                cov = np.array([[cov]], dtype=np.float64)
            cov = cov + self.eps * np.eye(cov.shape[0], dtype=np.float64)
            self.inv_cov_resid = np.linalg.inv(cov)

        return self

    def score_samples(self, x: np.ndarray, y_level: np.ndarray, y_delta: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y_level = np.asarray(y_level, dtype=np.float64)
        y_delta = np.asarray(y_delta, dtype=np.float64)

        r = self._build_residual_matrix(x, y_level, y_delta)

        if self.residual_score == "diag":
            return np.mean(r ** 2, axis=1)

        if self.mu_resid is None or self.inv_cov_resid is None:
            raise RuntimeError("Mahalanobis residual scorer not fit.")
        d = r - self.mu_resid
        return np.einsum("bi,ij,bj->b", d, self.inv_cov_resid, d)


def fit_predictive_variant(
    *,
    model_kind: str,
    residual_score: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train_levels: np.ndarray,
    y_train_deltas: np.ndarray,
    y_test_levels: np.ndarray,
    y_test_deltas: np.ndarray,
    alpha: float,
    mode: str,
    delta_mix: float,
    seed: int,
    engine: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    if model_kind == "ridge":
        level_model = engine.RidgePredictor(alpha=alpha)
        delta_model = engine.RidgePredictor(alpha=alpha)
    elif model_kind == "mlp":
        level_model = MLPRegressorWrapper(random_state=seed + 100)
        delta_model = MLPRegressorWrapper(random_state=seed + 101)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    det = GenericPredictiveDetector(
        level_model=level_model,
        delta_model=delta_model,
        mode=mode,
        delta_mix=delta_mix,
        residual_score=residual_score,
    ).fit(x_train, y_train_levels, y_train_deltas)

    train_scores = det.score_samples(x_train, y_train_levels, y_train_deltas)
    test_scores = det.score_samples(x_test, y_test_levels, y_test_deltas)
    return train_scores, test_scores


def print_metric_block(title: str, metrics: Dict[str, Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    for name, vals in metrics.items():
        print(f"{name:>28s} | AUROC={vals['auroc']:.4f} | AUPRC={vals['auprc']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reservoir-vs-raw predictive variants using qrydberg_qpr_reservoir_v42.py"
    )
    parser.add_argument("--engine-path", type=Path, default=Path("./qrydberg_qpr_reservoir_v42.py"))
    parser.add_argument("--save-json", type=Path, default=Path("./reservoir_vs_raw_variants_v43.json"))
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
    parser.add_argument("--disable-x", action="store_true")
    parser.add_argument("--disable-z", action="store_true")
    parser.add_argument("--disable-zz", action="store_true")
    parser.add_argument("--no-stepwise", action="store_true")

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
        collect_x=not args.disable_x,
        collect_z=not args.disable_z,
        collect_zz=not args.disable_zz,
        collect_stepwise=not args.no_stepwise,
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

    # data
    train_traces = engine.build_normal_traces(exp_cfg.num_train_normal_traces, trace_cfg, exp_cfg.seed, exp_cfg.show_progress)
    test_normal = engine.build_normal_traces(exp_cfg.num_test_normal_traces, trace_cfg, exp_cfg.seed + 1, exp_cfg.show_progress)
    test_anom = engine.build_anomalous_traces(
        exp_cfg.num_test_anomalous_traces_per_type,
        exp_cfg.anomaly_types,
        exp_cfg.anomaly_severity,
        trace_cfg,
        exp_cfg.seed + 2,
        exp_cfg.show_progress,
    )
    test_traces = test_normal + test_anom

    train_windows, test_windows = engine.prepare_window_sets(train_traces, test_traces, window_cfg)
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

    # reservoir features
    x_train_windows = np.stack([w["window"] for w in train_windows], axis=0)
    x_train_flat_steps = x_train_windows.reshape(-1, x_train_windows.shape[-1])
    input_scaler_steps = engine.Standardizer().fit(x_train_flat_steps)
    train_window_arrays = [input_scaler_steps.transform(np.asarray(w["window"], dtype=np.float32)) for w in train_windows]
    test_window_arrays = [input_scaler_steps.transform(np.asarray(w["window"], dtype=np.float32)) for w in test_windows]

    reservoir = engine.QPStructuredReservoir(reservoir_cfg, input_dim=x_train_windows.shape[-1])
    f_train = reservoir.batch_features(train_window_arrays, exp_cfg.show_progress, "Train reservoir features")
    f_test = reservoir.batch_features(test_window_arrays, exp_cfg.show_progress, "Test reservoir features")
    feat_scaler = engine.Standardizer().fit(f_train)
    f_train_s = feat_scaler.transform(f_train)
    f_test_s = feat_scaler.transform(f_test)

    # raw windows
    x_train_raw = flatten_windows(train_windows)
    x_test_raw = flatten_windows(test_windows)
    raw_scaler = engine.Standardizer().fit(x_train_raw)
    x_train_raw_s = raw_scaler.transform(x_train_raw)
    x_test_raw_s = raw_scaler.transform(x_test_raw)

    feature_sources = {
        "reservoir": (f_train_s, f_test_s),
        "raw": (x_train_raw_s, x_test_raw_s),
    }
    variants = [
        ("ridge", "diag"),
        ("ridge", "mahal"),
        ("mlp", "diag"),
        ("mlp", "mahal"),
    ]

    train_scores_by_model: Dict[str, np.ndarray] = {}
    test_scores_by_model: Dict[str, np.ndarray] = {}
    window_metrics: Dict[str, Dict[str, float]] = {}
    window_breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}
    trace_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    trace_breakdown: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    trace_criticality: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for source_name, (xtr, xte) in feature_sources.items():
        for model_kind, residual_score in variants:
            if model_kind == "mlp" and not SKLEARN_MLP_AVAILABLE:
                continue
            name = f"{source_name}_{model_kind}_{residual_score}"
            tr_s, te_s = fit_predictive_variant(
                model_kind=model_kind,
                residual_score=residual_score,
                x_train=xtr,
                x_test=xte,
                y_train_levels=y_train_levels_s,
                y_train_deltas=y_train_deltas_s,
                y_test_levels=y_test_levels_s,
                y_test_deltas=y_test_deltas_s,
                alpha=exp_cfg.ridge_alpha,
                mode=exp_cfg.predict_mode,
                delta_mix=exp_cfg.delta_mix,
                seed=args.seed,
                engine=engine,
            )
            te_s = engine.moving_average_by_trace(te_s, trace_ids_w, exp_cfg.smooth_width)
            te_s = engine.refine_predictive_scores(
                tr_s,
                te_s,
                trace_ids_w,
                tail_fraction=exp_cfg.tail_fraction,
                tail_boost=exp_cfg.score_tail_boost,
                cusum_boost=exp_cfg.score_cusum_boost,
                center_quantile=exp_cfg.score_center_quantile,
            )
            train_scores_by_model[name] = tr_s
            test_scores_by_model[name] = te_s
            window_metrics[name] = engine.compute_metrics(labels_w, te_s)
            window_breakdown[name] = engine.breakdown_binary_against_normal(labels_w, te_s, anomaly_types_w)

    for agg_method in ["max", "topk_mean", "tail_mean", "cusum_max"]:
        trace_metrics[agg_method] = {}
        trace_breakdown[agg_method] = {}
        trace_criticality[agg_method] = {}
        for name, scores in test_scores_by_model.items():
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
            trace_criticality[agg_method][name] = engine.criticality_breakdown(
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
            "reservoir": int(f_train.shape[1]),
            "raw": int(x_train_raw.shape[1]),
        },
        "window_metrics": window_metrics,
        "window_breakdown": window_breakdown,
        "trace_metrics": trace_metrics,
        "trace_breakdown": trace_breakdown,
        "trace_criticality_metrics": trace_criticality,
        "positive_prevalence": {
            "trace": float(sum(int(t["is_anomalous"]) for t in test_traces) / max(1, len(test_traces))),
            "window": float(labels_w.mean()),
        },
    }

    args.save_json.write_text(json.dumps(to_jsonable(out), indent=2))
    print(f"\nSaved: {args.save_json.resolve()}")
    print_metric_block("Window-level overall", out["window_metrics"])
    for agg_method in ["max", "topk_mean", "tail_mean", "cusum_max"]:
        print_metric_block(f"Trace-level overall ({agg_method})", out["trace_metrics"][agg_method])


if __name__ == "__main__":
    main()
