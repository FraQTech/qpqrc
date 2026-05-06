from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):  # type: ignore
        return x

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    IsolationForest = None
    OneClassSVM = None
    SKLEARN_AVAILABLE = False

DTYPE = torch.complex64
RDTYPE = torch.float32
DEFAULT_DEVICE = "cpu"
VERSION = "submission"


# ============================================================
# Utilities
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



def paulis(device: str = DEFAULT_DEVICE) -> Dict[str, torch.Tensor]:
    x = torch.tensor([[0, 1], [1, 0]], dtype=DTYPE, device=device)
    z = torch.tensor([[1, 0], [0, -1]], dtype=DTYPE, device=device)
    i = torch.eye(2, dtype=DTYPE, device=device)
    n = 0.5 * (i + z)
    return {"I": i, "X": x, "Z": z, "n": n}



def kron_all(ops: Sequence[torch.Tensor]) -> torch.Tensor:
    out = ops[0]
    for op in ops[1:]:
        out = torch.kron(out, op)
    return out


class Standardizer:
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std = np.where(self.std < self.eps, 1.0, self.std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer has not been fit yet.")
        x = np.asarray(x, dtype=np.float64)
        return ((x - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)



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



def maybe_progress(iterable: Iterable[Any], *, show: bool, desc: str) -> Iterable[Any]:
    return tqdm(iterable, disable=not show, desc=desc)


# ============================================================
# Configs
# ============================================================


@dataclass
class TraceSimConfig:
    num_sites: int = 6
    num_steps: int = 18
    dt: float = 0.08
    omega_start: float = 1.0
    omega_end: float = 1.0
    delta_start: float = -1.8
    delta_end: float = 1.8
    c6: float = 5.0
    shots: int = 128
    readout_error_p: float = 0.01
    measurement_loss_p: float = 0.00
    structure_k: float = math.pi
    device: str = DEFAULT_DEVICE


@dataclass
class ReservoirConfig:
    n_in: int = 3
    n_out: int = 5
    tau: float = 0.20
    input_scale: float = 0.90
    output_drive: float = 1.10
    output_detuning: float = 0.50
    coupling_scale: float = 0.90
    collect_x: bool = True
    collect_z: bool = True
    collect_zz: bool = True
    collect_stepwise: bool = True
    device: str = DEFAULT_DEVICE
    seed: int = 7


@dataclass
class WindowConfig:
    length: int = 10
    stride: int = 1
    horizons: Tuple[int, ...] = (1, 2)
    append_deltas: bool = True


@dataclass
class ExperimentConfig:
    num_train_normal_traces: int = 60
    num_test_normal_traces: int = 30
    num_test_anomalous_traces_per_type: int = 20
    anomaly_types: Tuple[str, ...] = (
        "drift",
        "field_spike",
        "pulse_dropout",
        "atom_loss",
        "readout_burst",
    )
    anomaly_severity: str = "strong"
    ridge_alpha: float = 1e-2
    smooth_width: int = 3
    trace_topk: int = 3
    tail_fraction: float = 0.4
    pca_var_explained: float = 0.95
    iforest_contamination: float = 0.15
    ocsvm_nu: float = 0.15
    ocsvm_gamma: str = "scale"
    predict_mode: str = "both"  # level, delta, both
    delta_mix: float = 0.65
    score_tail_boost: float = 0.20
    score_cusum_boost: float = 0.20
    score_center_quantile: float = 0.90
    seed: int = 3
    show_progress: bool = True


# ============================================================
# Exact Rydberg simulator
# ============================================================


class ExactRydberg1D:
    """Small exact 1D Rydberg-Ising simulator."""

    def __init__(self, cfg: TraceSimConfig):
        self.cfg = cfg
        self.device = cfg.device
        p = paulis(self.device)
        self.I = p["I"]
        self.X = p["X"]
        self.n = p["n"]
        self.dim = 2 ** cfg.num_sites

        self.x_ops = [self._single_site_op(self.X, i) for i in range(cfg.num_sites)]
        self.n_ops = [self._single_site_op(self.n, i) for i in range(cfg.num_sites)]
        self.nn_ops = {
            (i, j): self.n_ops[i] @ self.n_ops[j]
            for i in range(cfg.num_sites)
            for j in range(i + 1, cfg.num_sites)
        }
        self.zero_state = self._basis_state(0)

    def _basis_state(self, index: int) -> torch.Tensor:
        psi = torch.zeros(self.dim, dtype=DTYPE, device=self.device)
        psi[index] = 1.0 + 0.0j
        return psi

    def _single_site_op(self, op: torch.Tensor, site: int) -> torch.Tensor:
        ops = [self.I for _ in range(self.cfg.num_sites)]
        ops[site] = op
        return kron_all(ops)

    def interaction_strength(self, i: int, j: int) -> float:
        return self.cfg.c6 / (abs(i - j) ** 6)

    def hamiltonian(self, omega: float, delta: float, alive_mask: Optional[np.ndarray] = None) -> torch.Tensor:
        if alive_mask is None:
            alive_mask = np.ones(self.cfg.num_sites, dtype=bool)

        hamiltonian = torch.zeros((self.dim, self.dim), dtype=DTYPE, device=self.device)
        for i in range(self.cfg.num_sites):
            if not alive_mask[i]:
                continue
            hamiltonian = hamiltonian + 0.5 * omega * self.x_ops[i] - delta * self.n_ops[i]

        for (i, j), nn in self.nn_ops.items():
            if alive_mask[i] and alive_mask[j]:
                hamiltonian = hamiltonian + self.interaction_strength(i, j) * nn
        return hamiltonian

    def evolve(self, state: torch.Tensor, hamiltonian: torch.Tensor, dt: float) -> torch.Tensor:
        unitary = torch.matrix_exp((-1j * dt) * hamiltonian)
        out = unitary @ state
        return out / torch.linalg.norm(out)

    def sample_bitstrings(
        self,
        state: torch.Tensor,
        shots: int,
        readout_error_p: float,
        measurement_loss_p: float,
    ) -> np.ndarray:
        probs = torch.abs(state) ** 2
        probs = (probs / probs.sum()).detach().cpu().numpy()
        idx = np.random.choice(self.dim, size=shots, p=probs)
        bitstrings = ((idx[:, None] >> np.arange(self.cfg.num_sites - 1, -1, -1)) & 1).astype(np.float32)

        if readout_error_p > 0.0:
            flips = np.random.rand(*bitstrings.shape) < readout_error_p
            bitstrings = np.where(flips, 1.0 - bitstrings, bitstrings)

        if measurement_loss_p > 0.0:
            missing = np.random.rand(*bitstrings.shape) < measurement_loss_p
            bitstrings = bitstrings.astype(np.float32)
            bitstrings[missing] = np.nan
        return bitstrings

    def observables_from_samples(self, samples: np.ndarray) -> np.ndarray:
        nbar = np.nanmean(samples)

        phase = np.exp(1j * self.cfg.structure_k * np.arange(self.cfg.num_sites))
        valid = ~np.isnan(samples)
        filled = np.where(valid, samples, 0.0)
        counts = np.maximum(valid.sum(axis=1, keepdims=True), 1)
        amps = (filled * phase[None, :]).sum(axis=1, keepdims=True) / counts
        structure = np.mean(np.abs(amps.squeeze(-1)) ** 2).real

        def mean_pair(distance: int) -> float:
            vals = []
            for i in range(self.cfg.num_sites - distance):
                a = samples[:, i]
                b = samples[:, i + distance]
                mask = ~np.isnan(a) & ~np.isnan(b)
                if mask.any():
                    vals.append(np.mean(a[mask] * b[mask]))
            return float(np.mean(vals)) if vals else 0.0

        c1 = mean_pair(1)
        c2 = mean_pair(2)
        return np.array([float(nbar), float(structure), float(c1), float(c2)], dtype=np.float32)


# ============================================================
# Anomaly generation
# ============================================================


SEVERITY_TABLE = {
    "mild": {
        "drift_per_step": (0.02, 0.05),
        "delta_jump": (0.45, 0.90),
        "drop_fraction": (0.20, 0.45),
        "drop_duration": (2, 3),
        "readout_error_p": (0.05, 0.10),
        "shot_factor": (0.45, 0.70),
    },
    "medium": {
        "drift_per_step": (0.05, 0.12),
        "delta_jump": (0.80, 1.60),
        "drop_fraction": (0.35, 0.75),
        "drop_duration": (2, 4),
        "readout_error_p": (0.10, 0.22),
        "shot_factor": (0.20, 0.45),
    },
    "strong": {
        "drift_per_step": (0.10, 0.22),
        "delta_jump": (1.50, 2.80),
        "drop_fraction": (0.60, 0.92),
        "drop_duration": (3, 5),
        "readout_error_p": (0.20, 0.35),
        "shot_factor": (0.08, 0.25),
    },
}



def linear_schedule(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return float(start)
    alpha = step / float(total_steps - 1)
    return (1.0 - alpha) * start + alpha * end



def sample_anomaly_spec(num_steps: int, num_sites: int, anomaly_type: str, severity: str) -> Dict[str, object]:
    if severity not in SEVERITY_TABLE:
        raise ValueError(f"Unknown severity: {severity}")
    sev = SEVERITY_TABLE[severity]
    onset = random.randint(max(2, num_steps // 3), max(3, num_steps - 5))
    duration = random.randint(*sev["drop_duration"])
    spec: Dict[str, object] = {
        "type": anomaly_type,
        "onset": onset,
        "duration": duration,
        "severity": severity,
    }
    if anomaly_type == "drift":
        spec["drift_per_step"] = random.uniform(*sev["drift_per_step"])
    elif anomaly_type == "field_spike":
        spec["delta_jump"] = random.uniform(*sev["delta_jump"])
    elif anomaly_type == "pulse_dropout":
        spec["drop_fraction"] = random.uniform(*sev["drop_fraction"])
    elif anomaly_type == "atom_loss":
        spec["lost_site"] = random.randrange(0, num_sites)
    elif anomaly_type == "readout_burst":
        spec["readout_error_p"] = random.uniform(*sev["readout_error_p"])
        spec["shot_factor"] = random.uniform(*sev["shot_factor"])
    else:
        raise ValueError(f"Unknown anomaly type: {anomaly_type}")
    return spec



def modify_controls(
    step: int,
    omega: float,
    delta: float,
    shots: int,
    readout_error_p: float,
    alive_mask: np.ndarray,
    anomaly: Optional[Dict[str, object]],
) -> Tuple[float, float, int, float, np.ndarray, int]:
    if anomaly is None:
        return omega, delta, shots, readout_error_p, alive_mask, 0

    onset = int(anomaly["onset"])
    duration = int(anomaly["duration"])
    atype = str(anomaly["type"])
    active = onset <= step < onset + duration
    point_label = 1 if step >= onset else 0

    new_alive = alive_mask.copy()
    if atype == "drift" and step >= onset:
        delta = delta + float(anomaly["drift_per_step"]) * (step - onset + 1)
    elif atype == "field_spike" and step >= onset:
        delta = delta + float(anomaly["delta_jump"])
    elif atype == "pulse_dropout" and active:
        omega = omega * (1.0 - float(anomaly["drop_fraction"]))
    elif atype == "atom_loss" and step >= onset:
        lost_site = int(anomaly["lost_site"])
        if 0 <= lost_site < len(new_alive):
            new_alive[lost_site] = False
    elif atype == "readout_burst" and active:
        readout_error_p = float(anomaly["readout_error_p"])
        shots = max(16, int(shots * float(anomaly["shot_factor"])))

    return omega, delta, shots, readout_error_p, new_alive, point_label



def simulate_trace(simulator: ExactRydberg1D, cfg: TraceSimConfig, anomaly: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    state = simulator.zero_state.clone()
    alive_mask = np.ones(cfg.num_sites, dtype=bool)

    xs: List[np.ndarray] = []
    point_labels: List[int] = []
    for step in range(cfg.num_steps):
        omega = linear_schedule(cfg.omega_start, cfg.omega_end, step, cfg.num_steps)
        delta = linear_schedule(cfg.delta_start, cfg.delta_end, step, cfg.num_steps)
        shots = cfg.shots
        ro_p = cfg.readout_error_p

        omega, delta, shots, ro_p, alive_mask, point_label = modify_controls(
            step,
            omega,
            delta,
            shots,
            ro_p,
            alive_mask,
            anomaly,
        )

        hamiltonian = simulator.hamiltonian(omega=omega, delta=delta, alive_mask=alive_mask)
        state = simulator.evolve(state, hamiltonian, cfg.dt)
        samples = simulator.sample_bitstrings(
            state=state,
            shots=shots,
            readout_error_p=ro_p,
            measurement_loss_p=cfg.measurement_loss_p,
        )
        xs.append(simulator.observables_from_samples(samples))
        point_labels.append(point_label)

    x = np.stack(xs, axis=0)
    criticality_proxy = float(np.max(np.abs(np.diff(x[:, 1])))) if len(x) > 1 else 0.0
    return {
        "x": x,
        "point_labels": np.asarray(point_labels, dtype=np.int64),
        "is_anomalous": int(anomaly is not None),
        "anomaly": anomaly,
        "criticality_proxy": criticality_proxy,
    }



def build_normal_traces(num_traces: int, cfg: TraceSimConfig, seed: int, show_progress: bool) -> List[Dict[str, object]]:
    set_seed(seed)
    simulator = ExactRydberg1D(cfg)
    traces: List[Dict[str, object]] = []
    for _ in maybe_progress(range(num_traces), show=show_progress, desc="Generating normal traces"):
        traces.append(simulate_trace(simulator, cfg, anomaly=None))
    return traces



def build_anomalous_traces(
    num_traces_per_type: int,
    anomaly_types: Sequence[str],
    severity: str,
    cfg: TraceSimConfig,
    seed: int,
    show_progress: bool,
) -> List[Dict[str, object]]:
    set_seed(seed)
    simulator = ExactRydberg1D(cfg)
    traces: List[Dict[str, object]] = []
    iterator = tqdm(total=len(anomaly_types) * num_traces_per_type, disable=not show_progress, desc="Generating anomalous traces")
    for anomaly_type in anomaly_types:
        for _ in range(num_traces_per_type):
            anomaly = sample_anomaly_spec(cfg.num_steps, cfg.num_sites, anomaly_type, severity)
            traces.append(simulate_trace(simulator, cfg, anomaly=anomaly))
            iterator.update(1)
    iterator.close()
    return traces


# ============================================================
# Windowing
# ============================================================



def augment_window(window: np.ndarray, append_deltas: bool) -> np.ndarray:
    window = np.asarray(window, dtype=np.float32)
    if not append_deltas:
        return window
    deltas = np.diff(window, axis=0, prepend=window[:1])
    return np.concatenate([window, deltas], axis=1)



def windows_from_trace(trace: Dict[str, object], wcfg: WindowConfig, trace_id: int) -> List[Dict[str, object]]:
    x = np.asarray(trace["x"], dtype=np.float32)
    point_labels = np.asarray(trace["point_labels"], dtype=np.int64)
    anomaly = trace["anomaly"]
    anomaly_type = "normal" if anomaly is None else str(anomaly["type"])
    max_h = max(wcfg.horizons)
    windows: List[Dict[str, object]] = []

    for start in range(0, len(x) - wcfg.length - max_h + 1, wcfg.stride):
        end = start + wcfg.length
        current = x[end - 1]
        target_levels = np.stack([x[end - 1 + h] for h in wcfg.horizons], axis=0)
        target_deltas = target_levels - current[None, :]
        label = int(np.max(point_labels[start:end + max_h]))
        windows.append(
            {
                "window": augment_window(x[start:end], wcfg.append_deltas),
                "target_levels": target_levels,
                "target_deltas": target_deltas,
                "current": current,
                "label": label,
                "trace_id": trace_id,
                "trace_is_anomalous": int(trace["is_anomalous"]),
                "criticality_proxy": float(trace["criticality_proxy"]),
                "anomaly_type": anomaly_type,
                "target_indices": [end - 1 + h for h in wcfg.horizons],
            }
        )
    return windows



def prepare_window_sets(    train_traces: Sequence[Dict[str, object]],
    test_traces: Sequence[Dict[str, object]],
    wcfg: WindowConfig,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    train_windows: List[Dict[str, object]] = []
    test_windows: List[Dict[str, object]] = []
    for i, trace in enumerate(train_traces):
        train_windows.extend(windows_from_trace(trace, wcfg, trace_id=i))
    offset = len(train_traces)
    for i, trace in enumerate(test_traces):
        test_windows.extend(windows_from_trace(trace, wcfg, trace_id=offset + i))
    return train_windows, test_windows


# ============================================================
# Fixed QP-style reservoir
# ============================================================


class QPStructuredReservoir:
    """Fixed QP-style reservoir built from input/output partitioned Rydberg dynamics."""

    def __init__(self, cfg: ReservoirConfig, input_dim: int):
        self.cfg = cfg
        self.device = cfg.device
        self.input_dim = input_dim
        self.n_total = cfg.n_in + cfg.n_out
        self.dim = 2 ** self.n_total
        self.input_sites = list(range(cfg.n_in))
        self.output_sites = list(range(cfg.n_in, cfg.n_in + cfg.n_out))
        self.output_pairs = list(combinations(self.output_sites, 2))

        set_seed(cfg.seed)
        p = paulis(self.device)
        self.I = p["I"]
        self.X = p["X"]
        self.Z = p["Z"]
        self.x_ops = [self._single_site_op(self.X, i) for i in range(self.n_total)]
        self.z_signs = self._precompute_z_signs()

        self.enc_w = torch.randn(cfg.n_in, input_dim, dtype=RDTYPE, device=self.device) * cfg.input_scale
        self.enc_b = torch.randn(cfg.n_in, dtype=RDTYPE, device=self.device) * 0.2
        self.j = torch.randn(cfg.n_in, cfg.n_out, dtype=RDTYPE, device=self.device) * cfg.coupling_scale

        self.h_res = self._build_h_res()
        self.u_dyn = torch.matrix_exp((-1j * cfg.tau) * self.h_res)

        self.zero_state = torch.zeros(self.dim, dtype=DTYPE, device=self.device)
        self.zero_state[0] = 1.0 + 0.0j

    def _single_site_op(self, op: torch.Tensor, site: int) -> torch.Tensor:
        ops = [self.I for _ in range(self.n_total)]
        ops[site] = op
        return kron_all(ops)

    def _precompute_z_signs(self) -> Dict[int, torch.Tensor]:
        basis_idx = torch.arange(self.dim, device=self.device)
        signs: Dict[int, torch.Tensor] = {}
        for site in range(self.n_total):
            bitpos = self.n_total - 1 - site
            bits = (basis_idx >> bitpos) & 1
            signs[site] = torch.where(bits == 0, torch.ones_like(bits, dtype=RDTYPE), -torch.ones_like(bits, dtype=RDTYPE))
        return signs

    def _build_h_res(self) -> torch.Tensor:
        hamiltonian = torch.zeros((self.dim, self.dim), dtype=DTYPE, device=self.device)
        for out_site in self.output_sites:
            hamiltonian = hamiltonian + 0.5 * self.cfg.output_drive * self.x_ops[out_site]
        for i, in_site in enumerate(self.input_sites):
            n_in_diag = 0.5 * (self.z_signs[in_site] + 1.0)
            for j, out_site in enumerate(self.output_sites):
                n_out_diag = 0.5 * (self.z_signs[out_site] + 1.0)
                hamiltonian = hamiltonian + float(self.j[i, j].item()) * torch.diag((n_in_diag * n_out_diag).to(DTYPE))
        for out_site in self.output_sites:
            n_diag = 0.5 * (self.z_signs[out_site] + 1.0)
            hamiltonian = hamiltonian - self.cfg.output_detuning * torch.diag(n_diag.to(DTYPE))
        return hamiltonian

    def _inject(self, psi: torch.Tensor, x: np.ndarray) -> torch.Tensor:
        x_t = torch.tensor(x, dtype=RDTYPE, device=self.device)
        theta = self.enc_w @ x_t + self.enc_b
        total_phase = torch.zeros(self.dim, dtype=RDTYPE, device=self.device)
        for local_idx, site in enumerate(self.input_sites):
            total_phase = total_phase + theta[local_idx] * self.z_signs[site]
        phase = torch.exp((-1j) * total_phase.to(DTYPE))
        return phase * psi

    def _measure(self, psi: torch.Tensor) -> List[float]:
        probs = torch.abs(psi) ** 2
        feats: List[float] = []
        if self.cfg.collect_z:
            for site in self.output_sites:
                feats.append(float(torch.sum(probs * self.z_signs[site].to(probs.dtype)).real.item()))
        if self.cfg.collect_x:
            for site in self.output_sites:
                feats.append(float(torch.real(torch.conj(psi) @ (self.x_ops[site] @ psi)).item()))
        if self.cfg.collect_zz:
            for a, b in self.output_pairs:
                zz = torch.sum(probs * self.z_signs[a].to(probs.dtype) * self.z_signs[b].to(probs.dtype)).real
                feats.append(float(zz.item()))
        return feats

    def process_window(self, window: np.ndarray) -> np.ndarray:
        psi = self.zero_state.clone()
        feats: List[float] = []
        for x in window:
            psi = self._inject(psi, x)
            psi = self.u_dyn @ psi
            if self.cfg.collect_stepwise:
                feats.extend(self._measure(psi))
        if not self.cfg.collect_stepwise:
            feats.extend(self._measure(psi))
        return np.asarray(feats, dtype=np.float32)

    def batch_features(self, windows: Sequence[np.ndarray], show_progress: bool, desc: str) -> np.ndarray:
        feats = []
        for window in maybe_progress(windows, show=show_progress, desc=desc):
            feats.append(self.process_window(window))
        return np.stack(feats, axis=0)


# ============================================================
# Detectors
# ============================================================


class RidgePredictor:
    def __init__(self, alpha: float = 1e-2):
        self.alpha = alpha
        self.w: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgePredictor":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        xb = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
        reg = self.alpha * np.eye(xb.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        self.w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("RidgePredictor has not been fit yet.")
        x = np.asarray(x, dtype=np.float64)
        xb = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
        return xb @ self.w


class MultiHorizonPredictiveDetector:
    """Predict next-step levels and cumulative deltas; combine their whitened errors."""

    def __init__(self, alpha: float = 1e-2, mode: str = "both", delta_mix: float = 0.65):
        if mode not in {"level", "delta", "both"}:
            raise ValueError("mode must be one of: level, delta, both")
        self.alpha = alpha
        self.mode = mode
        self.delta_mix = float(delta_mix)
        self.level_model: Optional[RidgePredictor] = None
        self.delta_model: Optional[RidgePredictor] = None
        self.level_scale: Optional[np.ndarray] = None
        self.delta_scale: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y_level: np.ndarray, y_delta: np.ndarray) -> "MultiHorizonPredictiveDetector":
        y_level = np.asarray(y_level, dtype=np.float64)
        y_delta = np.asarray(y_delta, dtype=np.float64)
        if self.mode in {"level", "both"}:
            self.level_model = RidgePredictor(alpha=self.alpha).fit(x, y_level)
            resid = self.level_model.predict(x) - y_level
            self.level_scale = np.std(resid, axis=0)
            self.level_scale = np.where(self.level_scale < 1e-6, 1.0, self.level_scale)
        if self.mode in {"delta", "both"}:
            self.delta_model = RidgePredictor(alpha=self.alpha).fit(x, y_delta)
            resid = self.delta_model.predict(x) - y_delta
            self.delta_scale = np.std(resid, axis=0)
            self.delta_scale = np.where(self.delta_scale < 1e-6, 1.0, self.delta_scale)
        return self

    def score_samples(self, x: np.ndarray, y_level: np.ndarray, y_delta: np.ndarray) -> np.ndarray:
        scores: List[np.ndarray] = []
        weights: List[float] = []
        if self.level_model is not None and self.level_scale is not None:
            resid = (self.level_model.predict(x) - np.asarray(y_level, dtype=np.float64)) / self.level_scale
            scores.append(np.mean(resid ** 2, axis=1))
            weights.append(max(1e-6, 1.0 - self.delta_mix if self.mode == "both" else 1.0))
        if self.delta_model is not None and self.delta_scale is not None:
            resid = (self.delta_model.predict(x) - np.asarray(y_delta, dtype=np.float64)) / self.delta_scale
            scores.append(np.mean(resid ** 2, axis=1))
            weights.append(max(1e-6, self.delta_mix if self.mode == "both" else 1.0))
        if not scores:
            raise RuntimeError("Detector not fit.")
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()
        return sum(w * s for w, s in zip(weights, scores))


class GaussianOneClass:
    def __init__(self, eps: float = 1e-5):
        self.eps = eps
        self.mu: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None
        self.logdet: Optional[float] = None

    def fit(self, x: np.ndarray) -> "GaussianOneClass":
        x = np.asarray(x, dtype=np.float64)
        self.mu = x.mean(axis=0)
        cov = np.cov(x.T)
        if cov.ndim == 0:
            cov = np.array([[cov]], dtype=np.float64)
        cov = cov + self.eps * np.eye(cov.shape[0], dtype=np.float64)
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            raise RuntimeError("Covariance not positive definite.")
        self.inv_cov = np.linalg.inv(cov)
        self.logdet = float(logdet)
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        if self.mu is None or self.inv_cov is None or self.logdet is None:
            raise RuntimeError("Detector not fit.")
        dx = np.asarray(x, dtype=np.float64) - self.mu
        maha = np.einsum("bi,ij,bj->b", dx, self.inv_cov, dx)
        return 0.5 * (maha + self.logdet)


class PCAMahalanobis:
    def __init__(self, var_explained: float = 0.95, eps: float = 1e-5):
        self.var_explained = var_explained
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.components: Optional[np.ndarray] = None
        self.mu_pca: Optional[np.ndarray] = None
        self.inv_cov_pca: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "PCAMahalanobis":
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        xc = x - self.mean
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        vars_ = (s ** 2) / max(1, x.shape[0] - 1)
        ratio = vars_ / np.maximum(vars_.sum(), 1e-12)
        k = int(np.searchsorted(np.cumsum(ratio), self.var_explained) + 1)
        k = max(1, min(k, vt.shape[0]))
        self.components = vt[:k]
        z = xc @ self.components.T
        self.mu_pca = z.mean(axis=0)
        cov = np.cov(z.T)
        if cov.ndim == 0:
            cov = np.array([[cov]], dtype=np.float64)
        cov = cov + self.eps * np.eye(cov.shape[0], dtype=np.float64)
        self.inv_cov_pca = np.linalg.inv(cov)
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.components is None or self.mu_pca is None or self.inv_cov_pca is None:
            raise RuntimeError("Detector not fit.")
        z = (np.asarray(x, dtype=np.float64) - self.mean) @ self.components.T
        d = z - self.mu_pca
        return np.einsum("bi,ij,bj->b", d, self.inv_cov_pca, d)


class IsolationForestWrapper:
    def __init__(self, contamination: float, random_state: int):
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is not available.")
        self.model = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)

    def fit(self, x: np.ndarray) -> "IsolationForestWrapper":
        self.model.fit(x)
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x)


class OneClassSVMWrapper:
    def __init__(self, nu: float, gamma: str):
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is not available.")
        self.model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)

    def fit(self, x: np.ndarray) -> "OneClassSVMWrapper":
        self.model.fit(x)
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x)


# ============================================================
# Metrics and scoring helpers
# ============================================================



def _average_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(sorted_x):
        j = i + 1
        while j < len(sorted_x) and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks



def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(y_score)
    rank_sum = ranks[pos].sum()
    auc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)



def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    total_pos = int((y_true == 1).sum())
    if total_pos == 0:
        return float("nan")

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(y_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        group = y_sorted[i:j]
        tp += int((group == 1).sum())
        fp += int((group == 0).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / total_pos
        ap += precision * (recall - prev_recall)
        prev_recall = recall
        i = j
    return float(ap)



def compute_metrics(y_true: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    return {
        "auroc": roc_auc_score_np(y_true, score),
        "auprc": average_precision_np(y_true, score),
    }



def moving_average_by_trace(scores: np.ndarray, trace_ids: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return np.asarray(scores, dtype=np.float64).copy()
    scores = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(scores)
    kernel = np.ones(width, dtype=np.float64) / float(width)
    for trace_id in np.unique(trace_ids):
        idx = np.where(trace_ids == trace_id)[0]
        out[idx] = np.convolve(scores[idx], kernel, mode="same")
    return out

def refine_predictive_scores(
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    trace_ids_test: np.ndarray,
    tail_fraction: float,
    tail_boost: float,
    cusum_boost: float,
    center_quantile: float,
) -> np.ndarray:
    train_scores = np.asarray(train_scores, dtype=np.float64)
    test_scores = np.asarray(test_scores, dtype=np.float64)
    center = float(np.quantile(train_scores, center_quantile))
    out = test_scores.copy()
    for trace_id in np.unique(trace_ids_test):
        idx = np.where(trace_ids_test == trace_id)[0]
        s = test_scores[idx]
        tail_n = max(1, int(math.ceil(len(s) * tail_fraction)))
        tail_level = np.mean(s[-tail_n:])
        centered = s - center
        c = 0.0
        cmax = 0.0
        for v in centered:
            c = max(0.0, c + float(v))
            cmax = max(cmax, c)
        out[idx] = s + tail_boost * tail_level + cusum_boost * cmax / max(1, len(s))
    return out



def aggregate_trace_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    trace_ids: np.ndarray,
    anomaly_types: Sequence[str],
    criticality: np.ndarray,
    method: str,
    topk: int,
    tail_fraction: float,
    score_center: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    trace_ids = np.asarray(trace_ids, dtype=np.int64)
    anomaly_types = np.asarray(anomaly_types)
    criticality = np.asarray(criticality, dtype=np.float64)

    uniq = np.unique(trace_ids)
    trace_labels: List[int] = []
    trace_scores: List[float] = []
    trace_types: List[str] = []
    trace_criticality: List[float] = []

    for trace_id in uniq:
        idx = np.where(trace_ids == trace_id)[0]
        s = scores[idx]
        y = labels[idx]
        t = anomaly_types[idx]
        trace_labels.append(int(np.max(y)))
        trace_types.append("normal" if np.all(t == "normal") else next(tt for tt in t if tt != "normal"))
        trace_criticality.append(float(np.mean(criticality[idx])))

        if method == "max":
            trace_scores.append(float(np.max(s)))
        elif method == "mean":
            trace_scores.append(float(np.mean(s)))
        elif method == "topk_mean":
            k = min(topk, len(s))
            trace_scores.append(float(np.mean(np.sort(s)[-k:])))
        elif method == "tail_mean":
            n = max(1, int(math.ceil(len(s) * tail_fraction)))
            trace_scores.append(float(np.mean(s[-n:])))
        elif method == "cusum_max":
            center = float(score_center if score_center is not None else np.median(s))
            c = 0.0
            cmax = 0.0
            for v in s - center:
                c = max(0.0, c + float(v))
                cmax = max(cmax, c)
            trace_scores.append(float(cmax))
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    return {
        "labels": np.asarray(trace_labels, dtype=np.int64),
        "scores": np.asarray(trace_scores, dtype=np.float64),
        "anomaly_types": np.asarray(trace_types),
        "trace_ids": uniq,
        "criticality": np.asarray(trace_criticality, dtype=np.float64),
    }



def breakdown_binary_against_normal(labels: np.ndarray, scores: np.ndarray, anomaly_types: Sequence[str]) -> Dict[str, Dict[str, float]]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    anomaly_types = np.asarray(anomaly_types)
    out: Dict[str, Dict[str, float]] = {}
    for anomaly_type in sorted(set(anomaly_types)):
        if anomaly_type == "normal":
            continue
        mask = (anomaly_types == "normal") | (anomaly_types == anomaly_type)
        y = labels[mask]
        s = scores[mask]
        if len(np.unique(y)) >= 2:
            out[anomaly_type] = compute_metrics(y, s)
    return out



def criticality_breakdown(labels: np.ndarray, scores: np.ndarray, criticality: np.ndarray) -> Dict[str, Dict[str, float]]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    criticality = np.asarray(criticality, dtype=np.float64)
    if len(scores) < 9:
        return {}
    q1, q2 = np.quantile(criticality, [1 / 3, 2 / 3])
    bins = {
        "low": criticality <= q1,
        "mid": (criticality > q1) & (criticality <= q2),
        "high": criticality > q2,
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, mask in bins.items():
        y = labels[mask]
        if len(y) == 0 or len(np.unique(y)) < 2:
            continue
        out[name] = compute_metrics(y, scores[mask])
    return out


# ============================================================
# Main experiment
# ============================================================



def run_experiment_v4(
    trace_cfg: TraceSimConfig,
    reservoir_cfg: ReservoirConfig,
    window_cfg: WindowConfig,
    exp_cfg: ExperimentConfig,
) -> Dict[str, object]:
    set_seed(exp_cfg.seed)

    train_traces = build_normal_traces(exp_cfg.num_train_normal_traces, trace_cfg, exp_cfg.seed, exp_cfg.show_progress)
    test_normal_traces = build_normal_traces(exp_cfg.num_test_normal_traces, trace_cfg, exp_cfg.seed + 1, exp_cfg.show_progress)
    test_anom_traces = build_anomalous_traces(
        exp_cfg.num_test_anomalous_traces_per_type,
        exp_cfg.anomaly_types,
        exp_cfg.anomaly_severity,
        trace_cfg,
        exp_cfg.seed + 2,
        exp_cfg.show_progress,
    )
    test_traces = test_normal_traces + test_anom_traces

    train_windows, test_windows = prepare_window_sets(train_traces, test_traces, window_cfg)
    if not train_windows or not test_windows:
        raise RuntimeError("No windows were produced. Increase num_steps or reduce window length / horizons.")

    x_train_windows = np.stack([w["window"] for w in train_windows], axis=0)
    x_train_flat = x_train_windows.reshape(-1, x_train_windows.shape[-1])
    input_scaler = Standardizer().fit(x_train_flat)

    y_train_levels = np.stack([w["target_levels"].reshape(-1) for w in train_windows], axis=0)
    y_train_deltas = np.stack([w["target_deltas"].reshape(-1) for w in train_windows], axis=0)
    y_train_level_scaler = Standardizer().fit(y_train_levels)
    y_train_delta_scaler = Standardizer().fit(y_train_deltas)

    train_window_arrays = [input_scaler.transform(np.asarray(w["window"], dtype=np.float32)) for w in train_windows]
    test_window_arrays = [input_scaler.transform(np.asarray(w["window"], dtype=np.float32)) for w in test_windows]

    y_train_levels_scaled = y_train_level_scaler.transform(y_train_levels)
    y_test_levels_scaled = y_train_level_scaler.transform(np.stack([w["target_levels"].reshape(-1) for w in test_windows], axis=0))
    y_train_deltas_scaled = y_train_delta_scaler.transform(y_train_deltas)
    y_test_deltas_scaled = y_train_delta_scaler.transform(np.stack([w["target_deltas"].reshape(-1) for w in test_windows], axis=0))

    reservoir = QPStructuredReservoir(reservoir_cfg, input_dim=x_train_windows.shape[-1])
    f_train = reservoir.batch_features(train_window_arrays, exp_cfg.show_progress, "Train reservoir features")
    f_test = reservoir.batch_features(test_window_arrays, exp_cfg.show_progress, "Test reservoir features")

    feat_scaler = Standardizer().fit(f_train)
    f_train_scaled = feat_scaler.transform(f_train)
    f_test_scaled = feat_scaler.transform(f_test)

    labels_w = np.asarray([w["label"] for w in test_windows], dtype=np.int64)
    trace_ids_w = np.asarray([w["trace_id"] for w in test_windows], dtype=np.int64)
    anomaly_types_w = np.asarray([w["anomaly_type"] for w in test_windows])
    criticality_w = np.asarray([w["criticality_proxy"] for w in test_windows], dtype=np.float64)

    predictor = MultiHorizonPredictiveDetector(
        alpha=exp_cfg.ridge_alpha,
        mode=exp_cfg.predict_mode,
        delta_mix=exp_cfg.delta_mix,
    ).fit(f_train_scaled, y_train_levels_scaled, y_train_deltas_scaled)

    pred_scores_train = predictor.score_samples(f_train_scaled, y_train_levels_scaled, y_train_deltas_scaled)
    pred_scores_w = predictor.score_samples(f_test_scaled, y_test_levels_scaled, y_test_deltas_scaled)
    pred_scores_w = moving_average_by_trace(pred_scores_w, trace_ids_w, exp_cfg.smooth_width)
    pred_scores_w = refine_predictive_scores(
        pred_scores_train,
        pred_scores_w,
        trace_ids_w,
        tail_fraction=exp_cfg.tail_fraction,
        tail_boost=exp_cfg.score_tail_boost,
        cusum_boost=exp_cfg.score_cusum_boost,
        center_quantile=exp_cfg.score_center_quantile,
    )

    detectors: Dict[str, object] = {
        "gaussian": GaussianOneClass().fit(f_train_scaled),
        "pca_mahalanobis": PCAMahalanobis(var_explained=exp_cfg.pca_var_explained).fit(f_train_scaled),
    }
    if SKLEARN_AVAILABLE:
        detectors["iforest"] = IsolationForestWrapper(exp_cfg.iforest_contamination, exp_cfg.seed).fit(f_train_scaled)
        detectors["ocsvm"] = OneClassSVMWrapper(exp_cfg.ocsvm_nu, exp_cfg.ocsvm_gamma).fit(f_train_scaled)

    train_scores_by_model: Dict[str, np.ndarray] = {"predictive": pred_scores_train}
    window_scores: Dict[str, np.ndarray] = {"predictive": pred_scores_w}
    for name, detector in detectors.items():
        train_scores = detector.score_samples(f_train_scaled)
        test_scores = detector.score_samples(f_test_scaled)
        test_scores = moving_average_by_trace(test_scores, trace_ids_w, exp_cfg.smooth_width)
        train_scores_by_model[name] = train_scores
        window_scores[name] = test_scores

    window_metrics: Dict[str, Dict[str, float]] = {}
    window_breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, scores in window_scores.items():
        window_metrics[name] = compute_metrics(labels_w, scores)
        window_breakdown[name] = breakdown_binary_against_normal(labels_w, scores, anomaly_types_w)

    agg_methods = ["max", "topk_mean", "tail_mean", "cusum_max"]
    trace_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    trace_breakdown: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    trace_criticality_metrics: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    trace_scores: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for agg_method in agg_methods:
        trace_metrics[agg_method] = {}
        trace_breakdown[agg_method] = {}
        trace_criticality_metrics[agg_method] = {}
        trace_scores[agg_method] = {}
        for name, scores in window_scores.items():
            score_center = float(np.quantile(train_scores_by_model[name], exp_cfg.score_center_quantile))
            agg = aggregate_trace_scores(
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
            trace_metrics[agg_method][name] = compute_metrics(agg["labels"], agg["scores"])
            trace_breakdown[agg_method][name] = breakdown_binary_against_normal(agg["labels"], agg["scores"], agg["anomaly_types"])
            trace_criticality_metrics[agg_method][name] = criticality_breakdown(agg["labels"], agg["scores"], agg["criticality"])
            trace_scores[agg_method][name] = agg

    positive_prevalence_trace = float(sum(int(t["is_anomalous"]) for t in test_traces) / max(1, len(test_traces)))
    positive_prevalence_window = float(labels_w.mean())

    out: Dict[str, object] = {
        "configs": {
            "trace": asdict(trace_cfg),
            "reservoir": asdict(reservoir_cfg),
            "window": asdict(window_cfg),
            "experiment": asdict(exp_cfg),
        },
        "window_metrics": window_metrics,
        "window_breakdown": window_breakdown,
        "trace_metrics": trace_metrics,
        "trace_breakdown": trace_breakdown,
        "trace_criticality_metrics": trace_criticality_metrics,
        "train_window_scores": train_scores_by_model,
        "window_scores": window_scores,
        "window_labels": labels_w,
        "window_trace_ids": trace_ids_w,
        "window_anomaly_types": anomaly_types_w,
        "window_criticality": criticality_w,
        "trace_scores": trace_scores,
        "num_train_traces": len(train_traces),
        "num_test_traces": len(test_traces),
        "num_train_windows": len(train_windows),
        "num_test_windows": len(test_windows),
        "feature_dim": int(f_train.shape[1]),
        "sklearn_available": SKLEARN_AVAILABLE,
        "positive_prevalence": {
            "trace": positive_prevalence_trace,
            "window": positive_prevalence_window,
        },
    }
    return out


# ============================================================
# Sweep runner
# ============================================================



def clone_configs(
    trace_cfg: TraceSimConfig,
    reservoir_cfg: ReservoirConfig,
    window_cfg: WindowConfig,
    exp_cfg: ExperimentConfig,
) -> Tuple[TraceSimConfig, ReservoirConfig, WindowConfig, ExperimentConfig]:
    return (
        TraceSimConfig(**asdict(trace_cfg)),
        ReservoirConfig(**asdict(reservoir_cfg)),
        WindowConfig(**asdict(window_cfg)),
        ExperimentConfig(**asdict(exp_cfg)),
    )



def run_sweep(
    sweep_name: str,
    sweep_values: Sequence[Any],
    trace_cfg: TraceSimConfig,
    reservoir_cfg: ReservoirConfig,
    window_cfg: WindowConfig,
    exp_cfg: ExperimentConfig,
) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    iterator = maybe_progress(sweep_values, show=exp_cfg.show_progress, desc=f"Sweep: {sweep_name}")
    for value in iterator:
        tc, rc, wc, ec = clone_configs(trace_cfg, reservoir_cfg, window_cfg, exp_cfg)
        if sweep_name == "severity":
            ec.anomaly_severity = str(value)
        elif sweep_name == "window_length":
            wc.length = int(value)
        elif sweep_name == "n_out":
            rc.n_out = int(value)
        elif sweep_name == "delta_mix":
            ec.delta_mix = float(value)
        else:
            raise ValueError(f"Unknown sweep: {sweep_name}")
        out = run_experiment_v4(tc, rc, wc, ec)
        rows.append(
            {
                "value": value,
                "window_predictive": out["window_metrics"]["predictive"],
                "trace_predictive_max": out["trace_metrics"]["max"]["predictive"],
                "trace_predictive_cusum": out["trace_metrics"]["cusum_max"]["predictive"],
                "feature_dim": out["feature_dim"],
            }
        )
    return {"sweep": sweep_name, "rows": rows}

# ============================================================
# Reporting
# ============================================================



def print_metric_block(title: str, metrics: Dict[str, Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    for name, vals in metrics.items():
        print(f"{name:>16s} | AUROC={vals['auroc']:.4f} | AUPRC={vals['auprc']:.4f}")



def print_breakdown_block(title: str, breakdown: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print(f"\n=== {title} ===")
    for model_name, by_group in breakdown.items():
        print(f"\n[{model_name}]")
        for group, vals in by_group.items():
            print(f"{group:>16s} | AUROC={vals['auroc']:.4f} | AUPRC={vals['auprc']:.4f}")



def print_run_summary(out: Dict[str, object]) -> None:
    print("\n=== Run summary ===")
    print(f"Train traces:   {out['num_train_traces']}")
    print(f"Test traces:    {out['num_test_traces']}")
    print(f"Train windows:  {out['num_train_windows']}")
    print(f"Test windows:   {out['num_test_windows']}")
    print(f"Feature dim:    {out['feature_dim']}")
    print(f"sklearn avail:  {out['sklearn_available']}")
    print(f"Positive prevalence (trace/window): {out['positive_prevalence']['trace']:.3f} / {out['positive_prevalence']['window']:.3f}")

    print_metric_block("Window-level overall", out["window_metrics"])
    for agg_method in ["max", "topk_mean", "tail_mean", "cusum_max"]:
        print_metric_block(f"Trace-level overall ({agg_method})", out["trace_metrics"][agg_method])
    print_breakdown_block("Trace-level predictive by criticality (cusum_max)", out["trace_criticality_metrics"]["cusum_max"])


# ============================================================
# CLI
# ============================================================



def parse_int_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in text.split(",") if x.strip())



def parse_float_tuple(text: str) -> Tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())



def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QP-structured Rydberg reservoir anomaly detection experiment (v4).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--save-sweep-json", type=str, default="")

    parser.add_argument("--num-sites", type=int, default=6)
    parser.add_argument("--num-steps", type=int, default=18)
    parser.add_argument("--dt", type=float, default=0.08)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--omega-start", type=float, default=1.0)
    parser.add_argument("--omega-end", type=float, default=1.0)
    parser.add_argument("--delta-start", type=float, default=-1.8)
    parser.add_argument("--delta-end", type=float, default=1.8)
    parser.add_argument("--c6", type=float, default=5.0)
    parser.add_argument("--readout-error-p", type=float, default=0.01)
    parser.add_argument("--measurement-loss-p", type=float, default=0.00)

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

    parser.add_argument("--window-length", type=int, default=10)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--horizons", type=str, default="1,2")
    parser.add_argument("--disable-window-deltas", action="store_true")

    parser.add_argument("--num-train-normal-traces", type=int, default=60)
    parser.add_argument("--num-test-normal-traces", type=int, default=30)
    parser.add_argument("--num-test-anomalous-traces-per-type", type=int, default=20)
    parser.add_argument("--anomaly-types", type=str, default="drift,field_spike,pulse_dropout,atom_loss,readout_burst")
    parser.add_argument("--anomaly-severity", type=str, default="strong", choices=["mild", "medium", "strong"])

    parser.add_argument("--ridge-alpha", type=float, default=1e-2)
    parser.add_argument("--smooth-width", type=int, default=3)
    parser.add_argument("--trace-topk", type=int, default=3)
    parser.add_argument("--tail-fraction", type=float, default=0.4)
    parser.add_argument("--pca-var-explained", type=float, default=0.95)
    parser.add_argument("--iforest-contamination", type=float, default=0.15)
    parser.add_argument("--ocsvm-nu", type=float, default=0.15)
    parser.add_argument("--ocsvm-gamma", type=str, default="scale")
    parser.add_argument("--predict-mode", type=str, default="both", choices=["level", "delta", "both"])
    parser.add_argument("--delta-mix", type=float, default=0.65)
    parser.add_argument("--score-tail-boost", type=float, default=0.20)
    parser.add_argument("--score-cusum-boost", type=float, default=0.20)
    parser.add_argument("--score-center-quantile", type=float, default=0.90)

    parser.add_argument("--sweep", type=str, default="", choices=["", "severity", "window_length", "n_out", "delta_mix"])
    parser.add_argument("--severity-grid", type=str, default="mild,medium,strong")
    parser.add_argument("--window-grid", type=str, default="6,8,10,12")
    parser.add_argument("--nout-grid", type=str, default="3,4,5,6")
    parser.add_argument("--delta-mix-grid", type=str, default="0.35,0.5,0.65,0.8")
    return parser



def build_configs_from_args(args: argparse.Namespace) -> Tuple[TraceSimConfig, ReservoirConfig, WindowConfig, ExperimentConfig]:
    trace_cfg = TraceSimConfig(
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
        device=args.device,
    )
    reservoir_cfg = ReservoirConfig(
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
        device=args.device,
        seed=args.seed + 4,
    )
    window_cfg = WindowConfig(
        length=args.window_length,
        stride=args.window_stride,
        horizons=parse_int_tuple(args.horizons),
        append_deltas=not args.disable_window_deltas,
    )
    anomaly_types = tuple(x.strip() for x in args.anomaly_types.split(",") if x.strip())
    exp_cfg = ExperimentConfig(
        num_train_normal_traces=args.num_train_normal_traces,
        num_test_normal_traces=args.num_test_normal_traces,
        num_test_anomalous_traces_per_type=args.num_test_anomalous_traces_per_type,
        anomaly_types=anomaly_types,
        anomaly_severity=args.anomaly_severity,
        ridge_alpha=args.ridge_alpha,
        smooth_width=args.smooth_width,
        trace_topk=args.trace_topk,
        tail_fraction=args.tail_fraction,
        pca_var_explained=args.pca_var_explained,
        iforest_contamination=args.iforest_contamination,
        ocsvm_nu=args.ocsvm_nu,
        ocsvm_gamma=args.ocsvm_gamma,
        predict_mode=args.predict_mode,
        delta_mix=args.delta_mix,
        score_tail_boost=args.score_tail_boost,
        score_cusum_boost=args.score_cusum_boost,
        score_center_quantile=args.score_center_quantile,
        seed=args.seed,
        show_progress=not args.no_progress,
    )
    return trace_cfg, reservoir_cfg, window_cfg, exp_cfg



def main() -> None:
    args = build_arg_parser().parse_args()
    trace_cfg, reservoir_cfg, window_cfg, exp_cfg = build_configs_from_args(args)

    out = run_experiment_v4(trace_cfg, reservoir_cfg, window_cfg, exp_cfg)
    print_run_summary(out)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(to_jsonable(out), indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to: {out_path}")

    if args.sweep:
        if args.sweep == "severity":
            values = tuple(x.strip() for x in args.severity_grid.split(",") if x.strip())
        elif args.sweep == "window_length":
            values = parse_int_tuple(args.window_grid)
        elif args.sweep == "n_out":
            values = parse_int_tuple(args.nout_grid)
        elif args.sweep == "delta_mix":
            values = parse_float_tuple(args.delta_mix_grid)
        else:
            values = ()
        sweep_out = run_sweep(args.sweep, values, trace_cfg, reservoir_cfg, window_cfg, exp_cfg)
        print(f"\n=== Sweep summary: {args.sweep} ===")
        for row in sweep_out["rows"]:
            print(
                f"{str(row['value']):>10s} | "
                f"WinPred AUROC={row['window_predictive']['auroc']:.4f} | "
                f"TraceMax AUROC={row['trace_predictive_max']['auroc']:.4f} | "
                f"TraceCUSUM AUROC={row['trace_predictive_cusum']['auroc']:.4f}"
            )
        if args.save_sweep_json:
            sweep_path = Path(args.save_sweep_json)
            sweep_path.parent.mkdir(parents=True, exist_ok=True)
            sweep_path.write_text(json.dumps(to_jsonable(sweep_out), indent=2), encoding="utf-8")
            print(f"Saved sweep JSON to: {sweep_path}")


if __name__ == "__main__":
    main()