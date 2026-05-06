#!/usr/bin/env python3
"""Fast smoke test with very small trace counts. This is not a manuscript result."""
from pathlib import Path
import subprocess
import sys

Path("results").mkdir(exist_ok=True)
cmd = [
    sys.executable, "src/qpqrc_engine.py",
    "--seed", "1",
    "--num-train-normal-traces", "1",
    "--num-test-normal-traces", "1",
    "--num-test-anomalous-traces-per-type", "1",
    "--num-sites", "4",
    "--num-steps", "8",
    "--window-length", "3",
    "--horizons", "1",
    "--n-in", "2",
    "--n-out", "2",
    "--no-progress",
    "--save-json", "results/smoke_test_result.json",
]
print("Running:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
