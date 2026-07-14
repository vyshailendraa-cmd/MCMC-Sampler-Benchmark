"""
Benchmark emcee and dynesty on a synthetic two-dimensional Keplerian orbit.

The data are simulated, not observational. The random seed is fixed so the
experiment is reproducible.
"""
from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import emcee
from dynesty import NestedSampler
from dynesty.utils import resample_equal

SEED = 20260714
rng = np.random.default_rng(SEED)
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

N_OBS = 30
SIGMA = 0.06
TRUE = np.array([2.4, 0.32, 0.55, 0.35])  # a, e, omega, M0
MEAN_ANOMALY = np.linspace(0, 2*np.pi, N_OBS, endpoint=False)
BOUNDS = np.array([
    [1.0, 4.0],
    [0.0, 0.8],
    [-np.pi, np.pi],
    [0.0, 2*np.pi],
])

def solve_kepler(M, e, iterations=20):
    E = np.asarray(M, dtype=float).copy()
    for _ in range(iterations):
        E -= (E - e*np.sin(E) - M) / (1 - e*np.cos(E))
    return E

def orbit(theta):
    a, e, omega, M0 = theta
    E = solve_kepler((MEAN_ANOMALY + M0) % (2*np.pi), e)
    x0 = a * (np.cos(E) - e)
    y0 = a * np.sqrt(1-e**2) * np.sin(E)
    c, s = np.cos(omega), np.sin(omega)
    return c*x0 - s*y0, s*x0 + c*y0

x_true, y_true = orbit(TRUE)
x_obs = x_true + rng.normal(0, SIGMA, N_OBS)
y_obs = y_true + rng.normal(0, SIGMA, N_OBS)

def log_likelihood(theta):
    x_model, y_model = orbit(theta)
    residual = ((x_obs-x_model)/SIGMA)**2 + ((y_obs-y_model)/SIGMA)**2
    return -0.5*np.sum(residual) - 2*N_OBS*np.log(SIGMA*np.sqrt(2*np.pi))

def log_prior(theta):
    return 0.0 if np.all(theta >= BOUNDS[:,0]) and np.all(theta <= BOUNDS[:,1]) else -np.inf

def log_probability(theta):
    lp = log_prior(theta)
    return lp + log_likelihood(theta) if np.isfinite(lp) else -np.inf

def summarize(samples):
    q = np.percentile(samples, [16, 50, 84], axis=0)
    return {
        "median": q[1].tolist(),
        "minus": (q[1]-q[0]).tolist(),
        "plus": (q[2]-q[1]).tolist(),
    }

# emcee
ndim, nwalkers, nsteps = 4, 32, 1800
p0 = TRUE + rng.normal(0, [0.08, 0.03, 0.05, 0.05], (nwalkers, ndim))
p0[:,0] = np.clip(p0[:,0], 1.001, 3.999)
p0[:,1] = np.clip(p0[:,1], 0.001, 0.799)
p0[:,2] = np.clip(p0[:,2], -np.pi+0.001, np.pi-0.001)
p0[:,3] = np.mod(p0[:,3], 2*np.pi)

start = time.perf_counter()
sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
sampler.run_mcmc(p0, nsteps, progress=True)
emcee_runtime = time.perf_counter() - start
emcee_samples = sampler.get_chain(discard=500, thin=5, flat=True)

# dynesty
def prior_transform(u):
    return BOUNDS[:,0] + u*(BOUNDS[:,1]-BOUNDS[:,0])

start = time.perf_counter()
nested = NestedSampler(
    log_likelihood, prior_transform, ndim,
    nlive=350, bound="multi", sample="rwalk",
    rstate=np.random.default_rng(SEED)
)
nested.run_nested(dlogz=0.1, print_progress=True)
dynesty_runtime = time.perf_counter() - start
res = nested.results
weights = np.exp(res.logwt-res.logz[-1])
dynesty_samples = resample_equal(
    res.samples, weights, rstate=np.random.default_rng(17)
)

results = {
    "true": TRUE.tolist(),
    "sigma": SIGMA,
    "nobs": N_OBS,
    "emcee": {
        **summarize(emcee_samples),
        "runtime_s": emcee_runtime,
        "samples": len(emcee_samples),
        "likelihood_evals": nwalkers*nsteps,
        "acceptance": float(np.mean(sampler.acceptance_fraction)),
    },
    "dynesty": {
        **summarize(dynesty_samples),
        "runtime_s": dynesty_runtime,
        "samples": len(dynesty_samples),
        "likelihood_evals": int(res.ncall.sum()),
        "logz": float(res.logz[-1]),
        "logzerr": float(res.logzerr[-1]),
    },
}
np.savetxt(
    OUT/"synthetic_orbit_data.csv",
    np.c_[MEAN_ANOMALY, x_obs, y_obs, np.full(N_OBS, SIGMA)],
    delimiter=",",
    header="mean_anomaly_rad,x_obs,y_obs,sigma",
    comments=""
)
np.savez(OUT/"posterior_samples.npz", emcee=emcee_samples,
         dynesty=dynesty_samples, true=TRUE)
(OUT/"results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
