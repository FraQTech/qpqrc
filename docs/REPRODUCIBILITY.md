# Reproducibility notes

The final synthetic benchmark uses:

- 6 simulated Rydberg sites
- 18 time steps
- detuning ramp \(\Delta/\Omega=-1.8\rightarrow1.8\)
- fixed \(\Omega=1.0\)
- 128 shots per time step
- nominal readout error probability 0.01
- 60 normal training traces
- 30 normal test traces + 100 anomalous test traces
- anomaly families: drift, field spike, pulse dropout, atom loss, readout burst
- window length 10, stride 1, horizons 1 and 2
- QP-QRC reservoir with \(N_{in}=3\), \(N_{out}=5\), \(\tau=0.2\)
- ridge predictive detector with level/delta mixture weight 0.65
- seeds: 3, 11, 19, 27, 35

Run `python scripts/run_synthetic_multiseed.py` to regenerate the multiseed summary.
