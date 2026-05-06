from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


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


def percentile_against_reference(value: float, ref: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    if ref.size == 0:
        return float("nan")
    return float(100.0 * np.mean(ref <= value))


def robust_z_against_reference(value: float, ref: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    if ref.size == 0:
        return float("nan")
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    scale = max(1e-12, 1.4826 * mad)
    return float((value - med) / scale)


def grouped_percentile(value: float, group_values: np.ndarray) -> float:
    return percentile_against_reference(value, group_values)


def grouped_robust_z(value: float, group_values: np.ndarray) -> float:
    return robust_z_against_reference(value, group_values)


def infer_reference_indices(rows: List[Dict[str, Any]], score_key: str, k: int | None, frac: float) -> List[int]:
    n = len(rows)
    if n == 0:
        return []
    order = np.argsort([float(r[score_key]) for r in rows])
    if k is None:
        k = max(3, int(math.ceil(frac * n)))
    k = max(1, min(k, n))
    return [int(i) for i in order[:k]]


def group_key_source_L(row: Dict[str, Any]) -> str:
    return f"{row.get('source')}|L={row.get('L')}"


def calibrate_rows(rows: List[Dict[str, Any]], reference_indices: List[int]) -> List[Dict[str, Any]]:
    ref_tail = np.asarray([float(rows[i]["predictive_tail_mean_score"]) for i in reference_indices], dtype=np.float64)
    ref_max = np.asarray([float(rows[i]["predictive_max_score"]) for i in reference_indices], dtype=np.float64)
    ref_cusum = np.asarray([float(rows[i]["predictive_cusum_score"]) for i in reference_indices], dtype=np.float64)

    by_group_tail: Dict[str, np.ndarray] = {}
    by_group_max: Dict[str, np.ndarray] = {}
    by_group_cusum: Dict[str, np.ndarray] = {}
    for key_fn, name in [(group_key_source_L, "source_L")]:
        groups_tail: Dict[str, List[float]] = {}
        groups_max: Dict[str, List[float]] = {}
        groups_cusum: Dict[str, List[float]] = {}
        for row in rows:
            g = key_fn(row)
            groups_tail.setdefault(g, []).append(float(row["predictive_tail_mean_score"]))
            groups_max.setdefault(g, []).append(float(row["predictive_max_score"]))
            groups_cusum.setdefault(g, []).append(float(row["predictive_cusum_score"]))
        by_group_tail = {k: np.asarray(v, dtype=np.float64) for k, v in groups_tail.items()}
        by_group_max = {k: np.asarray(v, dtype=np.float64) for k, v in groups_max.items()}
        by_group_cusum = {k: np.asarray(v, dtype=np.float64) for k, v in groups_cusum.items()}

    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        g = group_key_source_L(row)
        tail = float(row["predictive_tail_mean_score"])
        mx = float(row["predictive_max_score"])
        cus = float(row["predictive_cusum_score"])
        r = dict(row)
        r["reference_pool_member"] = idx in set(reference_indices)
        r["within_aquila_tail_percentile_vs_reference"] = percentile_against_reference(tail, ref_tail)
        r["within_aquila_max_percentile_vs_reference"] = percentile_against_reference(mx, ref_max)
        r["within_aquila_cusum_percentile_vs_reference"] = percentile_against_reference(cus, ref_cusum)
        r["within_aquila_tail_robust_z_vs_reference"] = robust_z_against_reference(tail, ref_tail)
        r["within_aquila_max_robust_z_vs_reference"] = robust_z_against_reference(mx, ref_max)
        r["within_aquila_cusum_robust_z_vs_reference"] = robust_z_against_reference(cus, ref_cusum)
        r["group_source_L"] = g
        r["group_tail_percentile"] = grouped_percentile(tail, by_group_tail[g])
        r["group_max_percentile"] = grouped_percentile(mx, by_group_max[g])
        r["group_cusum_percentile"] = grouped_percentile(cus, by_group_cusum[g])
        r["group_tail_robust_z"] = grouped_robust_z(tail, by_group_tail[g])
        r["group_max_robust_z"] = grouped_robust_z(mx, by_group_max[g])
        r["group_cusum_robust_z"] = grouped_robust_z(cus, by_group_cusum[g])
        # Composite score favoring tail-mean and within-domain rarity.
        r["within_aquila_composite_score"] = float(
            0.6 * r["within_aquila_tail_robust_z_vs_reference"]
            + 0.2 * r["within_aquila_max_robust_z_vs_reference"]
            + 0.2 * r["within_aquila_cusum_robust_z_vs_reference"]
        )
        out.append(r)
    out.sort(key=lambda x: x["within_aquila_composite_score"], reverse=True)
    return out


def summarise(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-Aquila calibration for transfer scores.")
    parser.add_argument("--transfer-json", type=Path, default=Path("./results/aquila_transfer_results.json"))
    parser.add_argument("--save-json", type=Path, default=Path("./results/aquila_within_domain_results.json"))
    parser.add_argument("--reference-k", type=int, default=0, help="Number of lowest-score records to use as Aquila reference pool. 0 => use reference-frac.")
    parser.add_argument("--reference-frac", type=float, default=0.30, help="Fraction of lowest-score records to use when reference-k=0.")
    args = parser.parse_args()

    data = json.loads(args.transfer_json.read_text())
    rows = list(data["records_ranked_by_predictive_tail_mean"])
    if not rows:
        raise RuntimeError("No ranked records found in transfer JSON.")

    ref_idx = infer_reference_indices(
        rows,
        score_key="predictive_tail_mean_score",
        k=(args.reference_k if args.reference_k > 0 else None),
        frac=args.reference_frac,
    )
    calibrated = calibrate_rows(rows, ref_idx)

    out = {
        "source_transfer_json": str(args.transfer_json),
        "dataset_zip": data.get("dataset_zip"),
        "engine_path": data.get("engine_path"),
        "config": data.get("config", {}),
        "num_real_traces": data.get("num_real_traces", len(rows)),
        "feature_dim": data.get("feature_dim"),
        "reference_selection": {
            "method": "lowest predictive_tail_mean_score",
            "reference_indices_in_original_order": ref_idx,
            "reference_k": (args.reference_k if args.reference_k > 0 else len(ref_idx)),
            "reference_frac": args.reference_frac,
            "reference_ids": [rows[i]["id"] for i in ref_idx],
        },
        "summary": {
            "within_aquila_tail_robust_z_vs_reference": summarise(calibrated, "within_aquila_tail_robust_z_vs_reference"),
            "within_aquila_max_robust_z_vs_reference": summarise(calibrated, "within_aquila_max_robust_z_vs_reference"),
            "within_aquila_cusum_robust_z_vs_reference": summarise(calibrated, "within_aquila_cusum_robust_z_vs_reference"),
            "within_aquila_composite_score": summarise(calibrated, "within_aquila_composite_score"),
        },
        "records_ranked_by_within_aquila_composite": calibrated,
    }

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(to_jsonable(out), indent=2), encoding="utf-8")

    print(f"Loaded {len(rows)} Aquila records from {args.transfer_json}")
    print("Reference pool ids:")
    for rid in out["reference_selection"]["reference_ids"]:
        print(f"  - {rid}")
    print("\nTop records by within-Aquila composite score:")
    for row in calibrated[:10]:
        print(
            f"{str(row['source']):>5s} | {str(row['id']):>30s} | "
            f"L={row.get('L')} | Rb/a={row.get('Rb_by_a')} | "
            f"tail_z={row['within_aquila_tail_robust_z_vs_reference']:.3f} | "
            f"composite={row['within_aquila_composite_score']:.3f}"
        )
    print(f"\nSaved calibrated results to {args.save_json}")


if __name__ == "__main__":
    main()
