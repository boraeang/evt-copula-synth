"""Unit tests for Stage 1 (MarginalFilter) + the Numba GARCH kernel.

Coverage:
    * Numba kernel matches a pure-Python reference to 1e-10 across many seeds.
    * Output shape matches (n_samples, n_trials, n_assets).
    * Variance floor is respected when omega and recent eps are both ~0.
    * MarginalFilter recovers known AR(1) + GJR-GARCH parameters within
      reasonable tolerance for T=5000.
    * MarginalFilter exposes params in the (n_assets, 6) layout consumed by
      the Numba kernel, and presample as (n_assets, 3) last-state.
    * Round-trip: filter historical data, feed historical std_residuals back
      through the kernel using the *first*-observation presample, recover the
      historical returns to ~1e-8 (no innovation noise).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from evt_copula_synth.garch_numba import (
    simulate_garch_paths,
    simulate_garch_paths_python,
)
from evt_copula_synth.marginal_filter import MarginalFilter


# ---------------------------------------------------------- helpers
def _simulate_ar_gjr_garch(
    n: int,
    mu: float,
    phi: float,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    nu: float,
    seed: int,
) -> np.ndarray:
    """Generate one AR(1)+GJR-GARCH(1,1) path with standardized t innovations."""
    rng = np.random.default_rng(seed)
    # Standardized Student-t: scale by sqrt((nu-2)/nu) so var(z)=1.
    raw = rng.standard_t(df=nu, size=n)
    z = raw * np.sqrt((nu - 2.0) / nu)

    r = np.empty(n)
    eps = np.empty(n)
    var = np.empty(n)

    var[0] = omega / max(1.0 - alpha - beta - 0.5 * gamma, 1e-6)
    eps[0] = np.sqrt(var[0]) * z[0]
    r[0] = mu + eps[0]
    for t in range(1, n):
        ind = 1.0 if eps[t - 1] < 0 else 0.0
        var[t] = (
            omega
            + alpha * eps[t - 1] ** 2
            + gamma * eps[t - 1] ** 2 * ind
            + beta * var[t - 1]
        )
        eps[t] = np.sqrt(var[t]) * z[t]
        r[t] = mu + phi * r[t - 1] + eps[t]
    return r


# ===================================================================
# Numba kernel correctness
# ===================================================================
class TestNumbaKernel:
    def test_kernel_matches_python_reference_small(self):
        """1e-10 equivalence on a small problem (sanity)."""
        rng = np.random.default_rng(0)
        n_samples, n_trials, n_assets = 100, 20, 3
        z = rng.standard_normal((n_samples, n_trials, n_assets)).astype(np.float64)

        # Reasonable per-asset params [mu, phi, omega, alpha, gamma, beta]
        params = np.array(
            [
                [0.0005, 0.05, 1e-6, 0.05, 0.10, 0.85],
                [0.0001, -0.02, 5e-7, 0.04, 0.05, 0.90],
                [0.0010, 0.10, 2e-6, 0.07, 0.08, 0.80],
            ],
            dtype=np.float64,
        )
        # presample [r_T, eps_T, var_T]
        presample = np.array(
            [
                [0.001, 0.002, 1e-4],
                [-0.001, -0.0005, 8e-5],
                [0.005, -0.003, 1.5e-4],
            ],
            dtype=np.float64,
        )

        ref = simulate_garch_paths_python(z, params, presample)
        out = simulate_garch_paths(z, params, presample)
        assert out.shape == ref.shape == (n_samples, n_trials, n_assets)
        assert np.allclose(out, ref, atol=1e-10, rtol=0.0), (
            f"max abs diff = {np.max(np.abs(out - ref))}"
        )

    def test_kernel_matches_python_reference_large(self):
        """1e-10 equivalence on a realistic-sized problem (n=1000, trials=50,
        assets=5)."""
        rng = np.random.default_rng(123)
        n_samples, n_trials, n_assets = 1000, 50, 5
        z = rng.standard_normal((n_samples, n_trials, n_assets)).astype(np.float64)

        # Random but plausible param sets.
        params = np.empty((n_assets, 6), dtype=np.float64)
        params[:, 0] = rng.uniform(-0.001, 0.001, n_assets)         # mu
        params[:, 1] = rng.uniform(-0.10, 0.10, n_assets)           # phi
        params[:, 2] = rng.uniform(1e-7, 5e-6, n_assets)            # omega
        params[:, 3] = rng.uniform(0.02, 0.10, n_assets)            # alpha
        params[:, 4] = rng.uniform(0.0, 0.10, n_assets)             # gamma
        params[:, 5] = rng.uniform(0.80, 0.92, n_assets)            # beta
        # Ensure stationarity: alpha + beta + gamma/2 < 1.
        persist = params[:, 3] + params[:, 5] + 0.5 * params[:, 4]
        params[:, 5] = np.where(persist >= 0.99, 0.85, params[:, 5])

        presample = np.column_stack([
            rng.uniform(-0.005, 0.005, n_assets),
            rng.uniform(-0.005, 0.005, n_assets),
            rng.uniform(5e-5, 5e-4, n_assets),
        ]).astype(np.float64)

        ref = simulate_garch_paths_python(z, params, presample)
        out = simulate_garch_paths(z, params, presample)
        assert np.allclose(out, ref, atol=1e-10, rtol=0.0), (
            f"max abs diff = {np.max(np.abs(out - ref))}"
        )

    def test_kernel_zero_innovations_drift(self):
        """With z ≡ 0 the recursion degenerates to r_t = mu + phi * r_{t-1}.
        Verify exact match against the closed-form AR(1) sequence."""
        n_samples, n_trials, n_assets = 50, 1, 1
        z = np.zeros((n_samples, n_trials, n_assets), dtype=np.float64)
        params = np.array([[0.001, 0.5, 1e-6, 0.05, 0.0, 0.9]], dtype=np.float64)
        presample = np.array([[0.0, 0.0, 1e-4]], dtype=np.float64)

        out = simulate_garch_paths(z, params, presample)[:, 0, 0]
        # Closed form: r_t = mu + phi * r_{t-1}, r_{-1} = 0.
        expected = np.empty(n_samples)
        r_prev = 0.0
        for t in range(n_samples):
            r_prev = 0.001 + 0.5 * r_prev
            expected[t] = r_prev
        assert np.allclose(out, expected, atol=1e-12)

    def test_kernel_variance_floor(self):
        """When omega=0, alpha=gamma=0 and presample var=0 with eps=0, the
        recursion would otherwise step to var=0; the floor must keep it
        above 1e-12 so sqrt() is finite and r_t = mu + phi*r_{t-1} + 0."""
        z = np.ones((10, 1, 1), dtype=np.float64)
        params = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        presample = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        out = simulate_garch_paths(z, params, presample)
        assert np.all(np.isfinite(out))
        # var floored at 1e-12 → sigma = 1e-6, r = 0 + 0 + 1e-6 * 1 = 1e-6 each step.
        assert np.allclose(out[:, 0, 0], 1e-6, atol=1e-15)

    def test_kernel_paths_are_independent_across_trials(self):
        """Different innovations across trials must produce different paths."""
        rng = np.random.default_rng(7)
        z = rng.standard_normal((20, 5, 1)).astype(np.float64)
        params = np.array([[0.0, 0.0, 1e-4, 0.05, 0.05, 0.85]], dtype=np.float64)
        presample = np.array([[0.0, 0.0, 1e-3]], dtype=np.float64)
        out = simulate_garch_paths(z, params, presample)
        # No two trials should be identical.
        for j1 in range(5):
            for j2 in range(j1 + 1, 5):
                assert not np.allclose(out[:, j1, 0], out[:, j2, 0])


# ===================================================================
# MarginalFilter: shape, layout, fit-on-known-process recovery
# ===================================================================
class TestMarginalFilter:
    def test_attributes_after_fit(self):
        rng = np.random.default_rng(42)
        T, N = 1500, 3
        # Independent AR-GARCH paths.
        returns = np.column_stack(
            [
                _simulate_ar_gjr_garch(
                    T, mu=0.0005, phi=0.05, omega=2e-6, alpha=0.06,
                    gamma=0.08, beta=0.86, nu=8.0, seed=10 + i,
                )
                for i in range(N)
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mf = MarginalFilter().fit(returns)

        # Layout assertions.
        assert mf.params.shape == (N, 6)
        assert mf.nu.shape == (N,)
        assert mf.presample.shape == (N, 3)
        assert mf.std_residuals.shape == (T, N)
        assert mf.residuals.shape == (T, N)
        assert mf.cond_var.shape == (T, N)
        assert len(mf.fitted_models) == N
        assert len(mf.vol_model) == N

        # No NaNs leaked into the populated arrays.
        assert np.all(np.isfinite(mf.std_residuals))
        assert np.all(np.isfinite(mf.cond_var))
        assert np.all(mf.cond_var > 0)

        # Stationarity check on the fitted models we successfully fit as GJR.
        for i, kind in enumerate(mf.vol_model):
            if kind == "gjr":
                _, _, _, alpha, gamma, beta = mf.params[i]
                assert alpha + beta + 0.5 * gamma < 1.0

    def test_parameter_recovery_for_known_process(self):
        """T=5000 single-asset recovery of known AR(1)+GJR-GARCH params.

        Generous tolerances — MLE on GARCH has noticeable variance even at
        T=5000, especially for gamma and the t DoF.
        """
        true = dict(
            mu=0.0005, phi=0.08, omega=3e-6, alpha=0.06,
            gamma=0.10, beta=0.85, nu=8.0,
        )
        r = _simulate_ar_gjr_garch(
            n=5000, **true, seed=2026,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mf = MarginalFilter().fit(r.reshape(-1, 1))

        kind = mf.vol_model[0]
        assert kind == "gjr", f"expected 'gjr', got {kind!r}"

        mu, phi, omega, alpha, gamma, beta = mf.params[0]
        nu = float(mf.nu[0])

        # Tolerances chosen to be ~2-3 SE-wide. They are generous because we
        # only check that the fit landed in the right ballpark.
        assert abs(mu - true["mu"]) < 0.001
        assert abs(phi - true["phi"]) < 0.05
        assert abs(beta - true["beta"]) < 0.08
        assert abs(alpha + 0.5 * gamma - (true["alpha"] + 0.5 * true["gamma"])) < 0.05
        # nu often has significant noise — accept a wide band.
        assert 4.0 < nu < 30.0

    def test_filter_then_kernel_roundtrip(self):
        """Feed historical std_residuals back through the Numba kernel using
        the t=1 arch state as the presample, and recover ``r_hist[2:]``.

        We start the replay at t=2 (rather than t=1) because arch's GARCH
        initialization at t=0 (the variance it uses to compute ``var[1]``) is
        an internal choice — typically the sample variance — that does not
        match the kernel's recursion, which only uses ``presample[i, 2]`` as
        the previous variance. By taking ``cond_var[1]`` and ``residuals[1]``
        as the presample, the kernel's first step computes
        ``var[2] = omega + alpha*eps[1]^2 + gamma*eps[1]^2*I + beta*cond_var[1]``
        — exactly arch's formula at t=2. This isolates the test from arch's
        opaque t=0 initialization while still exercising every path between
        ``MarginalFilter`` and ``simulate_garch_paths``.
        """
        T = 2000
        r_hist = _simulate_ar_gjr_garch(
            T, mu=0.0003, phi=0.04, omega=1e-6, alpha=0.05,
            gamma=0.06, beta=0.90, nu=10.0, seed=11,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mf = MarginalFilter().fit(r_hist.reshape(-1, 1))

        z_for_kernel = mf.std_residuals[2:, 0:1][:, np.newaxis, :]  # (T-2, 1, 1)
        presample = np.array(
            [[r_hist[1], mf.residuals[1, 0], mf.cond_var[1, 0]]],
            dtype=np.float64,
        )
        replayed = simulate_garch_paths(
            z_for_kernel, mf.params, presample
        )[:, 0, 0]
        assert np.allclose(replayed, r_hist[2:], atol=1e-8), (
            f"max abs reconstruction error = {np.max(np.abs(replayed - r_hist[2:]))}"
        )

    def test_rejects_bad_inputs(self):
        mf = MarginalFilter()
        with pytest.raises(ValueError):
            mf.fit(np.array([[1.0, np.nan]] * 200))
        with pytest.raises(ValueError):
            mf.fit(np.zeros((50, 2)))   # too short
        with pytest.raises(ValueError):
            mf.fit(np.zeros((10, 2, 2)))  # 3-D

    def test_constant_series_falls_back(self):
        """A near-constant series should fall back to the constant-variance
        model rather than raising."""
        T = 500
        # Just barely non-constant to keep arch happy; the variance is tiny
        # enough to trigger the const fallback.
        rng = np.random.default_rng(0)
        r = np.full(T, 0.001) + rng.normal(0, 1e-12, T)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mf = MarginalFilter().fit(r.reshape(-1, 1))
        assert mf.vol_model[0] == "const"
        assert np.all(np.isfinite(mf.cond_var))
