#!/usr/bin/env python3
"""Run the final single-seed synthetic benchmark configuration used as the seed-3 reference."""
from pathlib import Path
import subprocess
import sys

Path("results").mkdir(exist_ok=True)
cmd = [
    sys.executable, "src/qpqrc_engine.py",
    "--seed", "3",
    "--save-json", "results/synthetic_seed3_results.json",
]
print("Running:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
