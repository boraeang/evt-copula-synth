"""Numba-accelerated AR(1) + GJR-GARCH(1,1) forward simulation kernel.

The recursion is inherently sequential in time, but parallel across assets
and trials. Numba's ``prange`` parallelizes the outer loops; the inner
time loop is JIT-compiled to near-C speed.

Recursion::

    sigma_t^2 = omega
              + alpha * eps_{t-1}^2
              + gamma * eps_{t-1}^2 * I[eps_{t-1} < 0]
              + beta  * sigma_{t-1}^2
    eps_t     = sigma_t * z_t                      (z_t supplied)
    r_t       = mu + phi * r_{t-1} + eps_t

A floor of ``1e-12`` is applied to the conditional variance to absorb the
rare floating-point underflow when ``omega`` is near zero and the recent
innovation history is small.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


_VAR_FLOOR = 1e-12


@njit(parallel=True, cache=True, fastmath=False)
def simulate_garch_paths(
    z_sim: np.ndarray,
    params: np.ndarray,
    presample: np.ndarray,
) -> np.ndarray:
    """Simulate AR(1) + GJR-GARCH(1,1) paths driven by user-supplied innovations.

    Parameters
    ----------
    z_sim : np.ndarray, shape (n_samples, n_trials, n_assets), float64
        Standardized innovations (e.g., from inverting copula uniforms through
        the per-asset semiparametric CDF).
    params : np.ndarray, shape (n_assets, 6), float64
        Per-asset parameters in the order
        ``[mu, phi, omega, alpha, gamma, beta]``.
    presample : np.ndarray, shape (n_assets, 3), float64
        Per-asset warm-start state ``[r_T, eps_T, sigma_T^2]`` — typically the
        last historical observation, residual, and conditional variance.

    Returns
    -------
    returns : np.ndarray, shape (n_samples, n_trials, n_assets), float64
        Simulated log-return paths.
    """
    n_samples, n_trials, n_assets = z_sim.shape
    out = np.empty((n_samples, n_trials, n_assets), dtype=np.float64)

    for i in prange(n_assets):
        mu = params[i, 0]
        phi = params[i, 1]
        omega = params[i, 2]
        alpha = params[i, 3]
        gamma = params[i, 4]
        beta = params[i, 5]
        r0 = presample[i, 0]
        eps0 = presample[i, 1]
        v0 = presample[i, 2]

        for j in prange(n_trials):
            r_prev = r0
            eps_prev = eps0
            var_prev = v0

            for t in range(n_samples):
                indicator = 1.0 if eps_prev < 0.0 else 0.0
                var_t = (
                    omega
                    + alpha * eps_prev * eps_prev
                    + gamma * eps_prev * eps_prev * indicator
                    + beta * var_prev
                )
                if var_t < _VAR_FLOOR:
                    var_t = _VAR_FLOOR
                sigma_t = np.sqrt(var_t)
                eps_t = sigma_t * z_sim[t, j, i]
                r_t = mu + phi * r_prev + eps_t

                out[t, j, i] = r_t
                r_prev = r_t
                eps_prev = eps_t
                var_prev = var_t

    return out


def simulate_garch_paths_python(
    z_sim: np.ndarray,
    params: np.ndarray,
    presample: np.ndarray,
) -> np.ndarray:
    """Pure-Python / NumPy reference implementation of the GARCH simulator.

    Functionally identical to :func:`simulate_garch_paths` but without
    Numba. Used as the ground truth in equivalence tests and as a fallback
    if Numba JIT compilation is unavailable.
    """
    z_sim = np.asarray(z_sim, dtype=np.float64)
    params = np.asarray(params, dtype=np.float64)
    presample = np.asarray(presample, dtype=np.float64)
    n_samples, n_trials, n_assets = z_sim.shape
    out = np.empty((n_samples, n_trials, n_assets), dtype=np.float64)

    for i in range(n_assets):
        mu, phi, omega, alpha, gamma, beta = params[i]
        r0, eps0, v0 = presample[i]
        for j in range(n_trials):
            r_prev = r0
            eps_prev = eps0
            var_prev = v0
            for t in range(n_samples):
                indicator = 1.0 if eps_prev < 0.0 else 0.0
                var_t = (
                    omega
                    + alpha * eps_prev * eps_prev
                    + gamma * eps_prev * eps_prev * indicator
                    + beta * var_prev
                )
                if var_t < _VAR_FLOOR:
                    var_t = _VAR_FLOOR
                sigma_t = np.sqrt(var_t)
                eps_t = sigma_t * z_sim[t, j, i]
                r_t = mu + phi * r_prev + eps_t

                out[t, j, i] = r_t
                r_prev = r_t
                eps_prev = eps_t
                var_prev = var_t
    return out
