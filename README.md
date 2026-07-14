# MCMC Sampler Benchmark

This project compares the affine-invariant ensemble MCMC sampler implemented
by `emcee` with nested sampling implemented by `dynesty`.

## Physics problem

Thirty noisy two-dimensional positions are generated from a Keplerian ellipse.
The inferred parameters are semi-major axis `a`, eccentricity `e`, orientation
angle `omega`, and initial mean anomaly `M0`.

The dataset is explicitly synthetic and is generated with a fixed random seed.

## Run

```bash
python -m pip install -r requirements.txt
python benchmark_orbit.py
```

The script writes the data, posterior samples, and numerical summary to
`outputs/`.

## Reproducibility

Random seed: `20260714`.

The manuscript reports one benchmark execution. Runtime is hardware-dependent,
so reruns may produce different timing while returning statistically equivalent
parameter estimates.
