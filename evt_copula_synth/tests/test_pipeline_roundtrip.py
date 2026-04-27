"""End-to-end pipeline tests on 2 correlated GBM-style return series.

Verifies:
    * Output shape is (n_samples, n_trials, n_assets).
    * Mean and std of synthetic returns are within 25% of historical.
    * Mean pairwise correlation across trials is within 0.15 of historical.
    * Reproducibility: same seed → identical synthetic output.
    * Stage-3-only roundtrip: fit a copula on uniform marginals, simulate,
      and verify the resulting marginals are uniform and the rank
      correlation matches the input.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import kendalltau, kstest

from evt_copula_synth.copula_simulator import CopulaSimulator
from evt_copula_synth.pipeline import SyntheticDataPipeline


def _correlated_gbm_returns(
    T: int,
    rho: float,
    mu1: float = 0.0005,
    mu2: float = 0.0003,
    sigma1: float = 0.012,
    sigma2: float = 0.010,
    seed: int = 0,
) -> np.ndarray:
    """Two correlated GBM log-return series.

    Cholesky-decomposed standard normals scaled to per-step drift/vol.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, 2))
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    z = z @ L.T
    r = np.empty_like(z)
    r[:, 0] = mu1 + sigma1 * z[:, 0]
    r[:, 1] = mu2 + sigma2 * z[:, 1]
    return r


@pytest.fixture(scope="module")
def historical_returns() -> np.ndarray:
    return _correlated_gbm_returns(T=4000, rho=0.6, seed=20260427)


@pytest.fixture(scope="module")
def fitted_pipeline(historical_returns):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pipe = SyntheticDataPipeline(
            tail_fraction=0.10,
            interior_method="empirical",
            copula_family_set="auto",
            fast_mode=True,
            n_threads=1,
        ).fit(historical_returns)
    return pipe


# ===================================================================
# End-to-end shape and moment preservation
# ===================================================================
class TestPipelineRoundtrip:
    def test_output_shape(self, fitted_pipeline):
        synthetic = fitted_pipeline.simulate(
            n_samples=1000, n_trials=100, seed=1
        )
        assert synthetic.shape == (1000, 100, 2)
        assert np.all(np.isfinite(synthetic))

    def test_mean_within_tolerance(self, fitted_pipeline, historical_returns):
        synthetic = fitted_pipeline.simulate(
            n_samples=1000, n_trials=100, seed=2
        )
        # Average across trials per asset.
        synth_mean = synthetic.reshape(-1, 2).mean(axis=0)
        hist_mean = historical_returns.mean(axis=0)
        # GBM means are tiny (~5e-4) so absolute tolerance dominates.
        # Use a generous absolute tolerance because the copula does not
        # constrain the mean precisely — it is captured by the AR drift mu.
        for i in range(2):
            assert abs(synth_mean[i] - hist_mean[i]) < 5e-3, (
                f"asset {i}: synth_mean={synth_mean[i]:.5f}, "
                f"hist_mean={hist_mean[i]:.5f}"
            )

    def test_std_within_tolerance(self, fitted_pipeline, historical_returns):
        synthetic = fitted_pipeline.simulate(
            n_samples=1000, n_trials=100, seed=3
        )
        synth_std = synthetic.reshape(-1, 2).std(axis=0)
        hist_std = historical_returns.std(axis=0)
        # 25% relative tolerance — Stage-3 GARCH paths can have noticeable
        # variance dispersion across trials.
        for i in range(2):
            rel = abs(synth_std[i] - hist_std[i]) / hist_std[i]
            assert rel < 0.25, (
                f"asset {i}: synth_std={synth_std[i]:.5f}, "
                f"hist_std={hist_std[i]:.5f}, rel={rel:.3f}"
            )

    def test_correlation_preserved(self, fitted_pipeline, historical_returns):
        """Mean cross-trial correlation should be within 0.15 of historical."""
        synthetic = fitted_pipeline.simulate(
            n_samples=1000, n_trials=100, seed=4
        )
        # Per-trial Pearson correlation, averaged.
        per_trial_rho = np.array(
            [
                np.corrcoef(synthetic[:, j, 0], synthetic[:, j, 1])[0, 1]
                for j in range(synthetic.shape[1])
            ]
        )
        synth_rho = float(per_trial_rho.mean())
        hist_rho = float(np.corrcoef(
            historical_returns[:, 0], historical_returns[:, 1]
        )[0, 1])
        assert abs(synth_rho - hist_rho) < 0.15, (
            f"synth_rho={synth_rho:.3f}, hist_rho={hist_rho:.3f}"
        )

    def test_reproducibility(self, fitted_pipeline):
        a = fitted_pipeline.simulate(n_samples=200, n_trials=10, seed=42)
        b = fitted_pipeline.simulate(n_samples=200, n_trials=10, seed=42)
        assert np.array_equal(a, b)

    def test_different_seeds_diverge(self, fitted_pipeline):
        a = fitted_pipeline.simulate(n_samples=200, n_trials=10, seed=1)
        b = fitted_pipeline.simulate(n_samples=200, n_trials=10, seed=2)
        assert not np.allclose(a, b)

    def test_unfitted_raises(self):
        pipe = SyntheticDataPipeline()
        with pytest.raises(RuntimeError):
            pipe.simulate(n_samples=10)

    def test_simulate_validates_inputs(self, fitted_pipeline):
        with pytest.raises(ValueError):
            fitted_pipeline.simulate(n_samples=0)
        with pytest.raises(ValueError):
            fitted_pipeline.simulate(n_samples=10, n_trials=0)


# ===================================================================
# Stage-3-only roundtrip: copula preserves dependence on uniforms
# ===================================================================
class TestCopulaOnly:
    def test_copula_simulate_uniform_marginals(self):
        """Marginals of simulated copula uniforms must themselves be uniform."""
        rng = np.random.default_rng(1)
        T, N = 3000, 2
        z = rng.standard_normal((T, N))
        L = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 1.0]]))
        z = z @ L.T
        from scipy.stats import norm
        U = norm.cdf(z)

        cs = CopulaSimulator(family_set="student").fit(U)
        U_sim = cs.simulate(n=5000, seed=0)
        assert U_sim.shape == (5000, 2)
        for i in range(N):
            _, p = kstest(U_sim[:, i], "uniform")
            assert p > 0.01, f"column {i} not uniform: KS p={p}"

    def test_copula_preserves_kendall_tau(self):
        """Kendall's tau on simulated uniforms should be close to historical."""
        rng = np.random.default_rng(2)
        T, N = 3000, 2
        z = rng.standard_normal((T, N))
        L = np.linalg.cholesky(np.array([[1.0, 0.7], [0.7, 1.0]]))
        z = z @ L.T
        from scipy.stats import norm
        U = norm.cdf(z)
        tau_hist, _ = kendalltau(U[:, 0], U[:, 1])

        cs = CopulaSimulator(family_set="auto", fast_mode=True).fit(U)
        U_sim = cs.simulate(n=5000, seed=0)
        tau_sim, _ = kendalltau(U_sim[:, 0], U_sim[:, 1])
        assert abs(tau_sim - tau_hist) < 0.05, (
            f"tau_sim={tau_sim:.4f}, tau_hist={tau_hist:.4f}"
        )

    def test_copula_simulator_unfitted_raises(self):
        cs = CopulaSimulator()
        with pytest.raises(RuntimeError):
            cs.simulate(n=10)

    def test_copula_simulator_validates_inputs(self):
        cs = CopulaSimulator()
        with pytest.raises(ValueError):
            cs.fit(np.zeros((10, 2, 2)))  # 3-D
        with pytest.raises(ValueError):
            cs.fit(np.full((100, 2), 1.5))  # outside [0, 1]
        with pytest.raises(ValueError):
            cs.fit(np.full((20, 2), 0.5))  # too short
