"""Unit tests for SemiParametricCDF (Stage 2).

Coverage:
    * Continuity at both tail thresholds (interior formula vs. tail formula).
    * Strict monotonicity of F across the full real line.
    * Exact inverse: ppf(cdf(z)) == z to 1e-6 across all three regions.
    * Output of cdf() on the fitting sample is approximately Uniform(0,1).
    * GPD parameter recovery from a sample with a known upper tail.
    * Vectorization: arrays in -> arrays out, shape preservation.
    * floc=0 invariant (regression: GPD location must be fixed at zero).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import genpareto, kstest, norm, t as student_t

from evt_copula_synth.semiparametric_cdf import SemiParametricCDF


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def heavy_tail_sample() -> np.ndarray:
    """Student-t(df=5) sample — financial-data-like tails.

    Heavier than Gaussian, so the fitted GPD shape parameters are positive
    (xi > 0) in both tails. This gives the GPD an unbounded support, which
    is required for strict monotonicity and exact roundtrip across the full
    real line. (For xi < 0 the GPD has a finite endpoint and F is flat
    beyond it; that case is exercised separately in
    ``test_bounded_tail_behavior``.)
    """
    rng = np.random.default_rng(20260427)
    return student_t.rvs(df=5, size=5000, random_state=rng)


@pytest.fixture(scope="module")
def fitted_cdf(heavy_tail_sample) -> SemiParametricCDF:
    cdf = SemiParametricCDF(tail_fraction=0.10, interior_method="empirical")
    cdf.fit(heavy_tail_sample)
    # Guard the assumption underlying the strict-monotonicity / roundtrip tests.
    assert cdf.xi_upper > 0, f"expected positive upper xi, got {cdf.xi_upper}"
    assert cdf.xi_lower > 0, f"expected positive lower xi, got {cdf.xi_lower}"
    return cdf


# -------------------------------------------------------------- basic API
def test_init_validation():
    with pytest.raises(ValueError):
        SemiParametricCDF(tail_fraction=0.0)
    with pytest.raises(ValueError):
        SemiParametricCDF(tail_fraction=0.5)
    with pytest.raises(ValueError):
        SemiParametricCDF(tail_fraction=-0.1)
    with pytest.raises(ValueError):
        SemiParametricCDF(interior_method="spline")  # type: ignore[arg-type]


def test_must_fit_before_use():
    cdf = SemiParametricCDF()
    with pytest.raises(RuntimeError):
        cdf.cdf(np.array([0.0]))
    with pytest.raises(RuntimeError):
        cdf.ppf(np.array([0.5]))


def test_fit_rejects_non_finite():
    cdf = SemiParametricCDF()
    with pytest.raises(ValueError):
        cdf.fit(np.array([1.0, 2.0, np.nan, 3.0] * 50))
    with pytest.raises(ValueError):
        cdf.fit(np.array([1.0, np.inf, 3.0] * 50))


def test_fit_rejects_too_short():
    cdf = SemiParametricCDF()
    with pytest.raises(ValueError):
        cdf.fit(np.linspace(-1, 1, 20))


# ------------------------------------------------------------- floc=0 check
def test_genpareto_fit_uses_floc_zero(heavy_tail_sample):
    """Regression: a non-zero GPD location would shift the tail and break
    boundary continuity. Refit explicitly with floc=0 and confirm that the
    location is exactly zero, then confirm the fitted xi/beta match what
    SemiParametricCDF stored.
    """
    cdf = SemiParametricCDF(tail_fraction=0.10).fit(heavy_tail_sample)

    # Recompute upper-tail exceedances from the same threshold.
    upper_exc = heavy_tail_sample[heavy_tail_sample > cdf.q_upper] - cdf.q_upper
    xi, loc, beta = genpareto.fit(upper_exc, floc=0)
    assert loc == 0.0
    assert np.isclose(xi, cdf.xi_upper, atol=1e-12)
    assert np.isclose(beta, cdf.beta_upper, atol=1e-12)

    lower_exc = cdf.q_lower - heavy_tail_sample[heavy_tail_sample < cdf.q_lower]
    xi, loc, beta = genpareto.fit(lower_exc, floc=0)
    assert loc == 0.0
    assert np.isclose(xi, cdf.xi_lower, atol=1e-12)
    assert np.isclose(beta, cdf.beta_lower, atol=1e-12)


# ----------------------------------------------------------- continuity
def test_continuity_at_lower_threshold(fitted_cdf):
    """F(q_lower) computed from the interior formula must equal F(q_lower)
    computed from the lower-tail formula, both equal to tail_fraction.
    """
    tf = fitted_cdf.tail_fraction
    q_lo = fitted_cdf.q_lower

    # Interior formula at exactly q_lower (mask routes this to interior).
    f_at = float(fitted_cdf.cdf(np.array([q_lo]))[0])
    assert abs(f_at - tf) < 1e-10

    # Lower-tail formula limit as z -> q_lower from below: closed form yields tf.
    eps_grid = np.array([1e-12, 1e-10, 1e-8])
    f_below = fitted_cdf.cdf(q_lo - eps_grid)
    # As eps -> 0, F(q_lo - eps) -> tf.
    assert np.all(f_below <= tf + 1e-10)
    assert abs(f_below[0] - tf) < 1e-9


def test_continuity_at_upper_threshold(fitted_cdf):
    tf = fitted_cdf.tail_fraction
    q_hi = fitted_cdf.q_upper

    f_at = float(fitted_cdf.cdf(np.array([q_hi]))[0])
    assert abs(f_at - (1.0 - tf)) < 1e-10

    eps_grid = np.array([1e-12, 1e-10, 1e-8])
    f_above = fitted_cdf.cdf(q_hi + eps_grid)
    assert np.all(f_above >= 1.0 - tf - 1e-10)
    assert abs(f_above[0] - (1.0 - tf)) < 1e-9


# ------------------------------------------------------------ monotonicity
def test_monotonicity_across_full_range(fitted_cdf):
    """F(z) must be strictly increasing across the full real line."""
    z = np.linspace(fitted_cdf.q_lower - 6.0, fitted_cdf.q_upper + 6.0, 10_000)
    u = fitted_cdf.cdf(z)
    assert u.shape == z.shape
    assert np.all(np.diff(u) > 0), "CDF is not strictly increasing"
    # Range bounds.
    assert u.min() > 0.0
    assert u.max() < 1.0


def test_ppf_monotonicity(fitted_cdf):
    u = np.linspace(1e-6, 1.0 - 1e-6, 10_000)
    z = fitted_cdf.ppf(u)
    assert np.all(np.diff(z) > 0), "PPF is not strictly increasing"


# --------------------------------------------------------------- roundtrip
def test_roundtrip_z_to_u_to_z(fitted_cdf):
    """ppf(cdf(z)) == z for 10,000 random z values spanning all three regions."""
    rng = np.random.default_rng(0)
    # Mix: some lower tail, some interior, some upper tail.
    lo = fitted_cdf.q_lower
    hi = fitted_cdf.q_upper
    z_lower = rng.uniform(lo - 4.0, lo - 1e-6, size=3000)
    z_interior = rng.uniform(lo + 1e-6, hi - 1e-6, size=4000)
    z_upper = rng.uniform(hi + 1e-6, hi + 4.0, size=3000)
    z = np.concatenate([z_lower, z_interior, z_upper])

    u = fitted_cdf.cdf(z)
    z_back = fitted_cdf.ppf(u)
    assert np.allclose(z, z_back, atol=1e-6), (
        f"max abs error = {np.max(np.abs(z - z_back))}"
    )


def test_roundtrip_u_to_z_to_u(fitted_cdf):
    """cdf(ppf(u)) == u for 10,000 uniforms across (0, 1)."""
    rng = np.random.default_rng(1)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=10_000)
    z = fitted_cdf.ppf(u)
    u_back = fitted_cdf.cdf(z)
    assert np.allclose(u, u_back, atol=1e-8), (
        f"max abs error = {np.max(np.abs(u - u_back))}"
    )


def test_roundtrip_at_thresholds(fitted_cdf):
    tf = fitted_cdf.tail_fraction
    # u = tf -> z = q_lower
    z_at_tf = float(fitted_cdf.ppf(np.array([tf]))[0])
    assert abs(z_at_tf - fitted_cdf.q_lower) < 1e-10
    # u = 1 - tf -> z = q_upper
    z_at_1mtf = float(fitted_cdf.ppf(np.array([1.0 - tf]))[0])
    assert abs(z_at_1mtf - fitted_cdf.q_upper) < 1e-10


# ----------------------------------------------------------- uniform output
def test_cdf_on_sample_is_uniform(fitted_cdf, heavy_tail_sample):
    u = fitted_cdf.cdf(heavy_tail_sample)
    assert np.all(u > 0.0) and np.all(u < 1.0)
    # KS test against U(0, 1).
    _, p_value = kstest(u, "uniform")
    assert p_value > 0.01, f"KS p-value too small: {p_value}"


# ------------------------------------------------------- parameter recovery
def test_known_gpd_upper_tail_recovery():
    """Recover GPD shape and scale from a sample whose upper tail truly is GPD.

    Construct a sample where:
        * the bottom 90% is N(0, 1) truncated above the 90th percentile;
        * the top 10% is q_high + GPD(xi_true=0.2, beta_true=1.0).
    Then SemiParametricCDF should recover xi_upper ~= 0.2, beta_upper ~= 1.0.
    """
    rng = np.random.default_rng(42)
    n = 8000
    n_tail = int(round(0.10 * n))
    n_body = n - n_tail
    threshold = norm.ppf(0.90)  # 90th percentile of N(0, 1)

    # Body: standard normal truncated above by `threshold` via inverse CDF.
    u_body = rng.uniform(0.0, 0.90, size=n_body)
    body = norm.ppf(u_body)

    # Upper tail: threshold + GPD(0.2, 1.0).
    xi_true, beta_true = 0.2, 1.0
    tail = threshold + genpareto.rvs(
        xi_true, scale=beta_true, size=n_tail, random_state=rng
    )

    z = np.concatenate([body, tail])
    rng.shuffle(z)

    cdf = SemiParametricCDF(tail_fraction=0.10).fit(z)

    # Generous tolerances: GPD MLE has noticeable variance even with ~800
    # exceedances. Standard error scales like beta * sqrt((1+xi)/n), so a
    # tolerance band of ~0.1 on xi and ~0.2 on beta is well within ~2 SE.
    assert abs(cdf.xi_upper - xi_true) < 0.12
    assert abs(cdf.beta_upper - beta_true) < 0.25


# ----------------------------------------------------------- vectorization
def test_cdf_vectorization_shapes(fitted_cdf):
    """cdf() and ppf() must accept arrays of arbitrary shape and preserve it."""
    rng = np.random.default_rng(7)
    z2d = rng.standard_normal((50, 30))
    u = fitted_cdf.cdf(z2d)
    assert u.shape == z2d.shape
    z_back = fitted_cdf.ppf(u)
    assert z_back.shape == z2d.shape
    assert np.allclose(z2d, z_back, atol=1e-6)


def test_cdf_scalar_input(fitted_cdf):
    """Scalar inputs should produce 0-d outputs (no implicit shape changes)."""
    u = fitted_cdf.cdf(np.float64(0.0))
    assert np.ndim(u) == 0
    z = fitted_cdf.ppf(np.float64(0.5))
    assert np.ndim(z) == 0


def test_ppf_clips_extreme_uniforms(fitted_cdf):
    """ppf at u=0 or u=1 must not produce inf — the clip to [eps, 1-eps] handles
    GPD ppf(1) == inf for xi >= 0."""
    z = fitted_cdf.ppf(np.array([0.0, 1.0]))
    assert np.all(np.isfinite(z))


def test_cdf_handles_extreme_z(fitted_cdf):
    """Far in either tail, F is in (0, 1) and finite."""
    z = np.array([-50.0, -20.0, 20.0, 50.0])
    u = fitted_cdf.cdf(z)
    assert np.all(u >= 0.0)
    assert np.all(u <= 1.0)
    assert np.all(np.isfinite(u))


# --------------------------------------------------- KDE interior smoke test
def test_kde_interior_method():
    """KDE-based interior should also satisfy the contract (continuity +
    roundtrip), at slightly looser tolerance than empirical because of grid
    discretization."""
    rng = np.random.default_rng(101)
    z = rng.standard_normal(3000)
    cdf = SemiParametricCDF(tail_fraction=0.10, interior_method="kde").fit(z)

    # Boundary continuity.
    tf = cdf.tail_fraction
    assert abs(float(cdf.cdf(np.array([cdf.q_lower]))[0]) - tf) < 1e-10
    assert abs(float(cdf.cdf(np.array([cdf.q_upper]))[0]) - (1.0 - tf)) < 1e-10

    # Roundtrip — KDE grid has finite resolution so loosen the tolerance.
    z_test = rng.uniform(cdf.q_lower + 1e-3, cdf.q_upper - 1e-3, size=2000)
    u = cdf.cdf(z_test)
    z_back = cdf.ppf(u)
    assert np.allclose(z_test, z_back, atol=1e-3)


# --------------------------------------------- bounded-tail (xi < 0) case
def test_bounded_tail_behavior():
    """When the fitted GPD shape is negative the GPD has a finite endpoint
    at threshold +- beta/|xi|. F is constant beyond it (saturated at 0 in the
    lower tail / 1 in the upper tail), and ppf at extreme uniforms must clip
    to that finite endpoint rather than blowing up. This is the only correct
    behavior for the bounded case — the spec calls this out explicitly.
    """
    rng = np.random.default_rng(7)
    z = rng.standard_normal(5000)  # normal data → typically negative xi
    cdf = SemiParametricCDF(tail_fraction=0.10).fit(z)

    if cdf.xi_upper < 0:
        tail_width = cdf.beta_upper / abs(cdf.xi_upper)
        endpoint = cdf.q_upper + tail_width
        # F at and beyond the endpoint is exactly 1.
        f_at = float(cdf.cdf(np.array([endpoint]))[0])
        f_beyond = float(cdf.cdf(np.array([endpoint + 5.0]))[0])
        assert abs(f_at - 1.0) < 1e-10
        assert abs(f_beyond - 1.0) < 1e-10
        # Roundtrip holds within support — restrict to the inner 80% of the
        # tail to stay clear of the F→1 saturation region where the [eps, 1-eps]
        # clip in ppf() costs precision. (Beyond ~95% of the tail width, F is
        # numerically indistinguishable from 1.)
        z_in = rng.uniform(
            cdf.q_upper + 1e-3, cdf.q_upper + 0.8 * tail_width, size=200
        )
        assert np.allclose(z_in, cdf.ppf(cdf.cdf(z_in)), atol=1e-6)

    if cdf.xi_lower < 0:
        tail_width = cdf.beta_lower / abs(cdf.xi_lower)
        endpoint = cdf.q_lower - tail_width
        f_at = float(cdf.cdf(np.array([endpoint]))[0])
        f_beyond = float(cdf.cdf(np.array([endpoint - 5.0]))[0])
        assert abs(f_at - 0.0) < 1e-10
        assert abs(f_beyond - 0.0) < 1e-10
        z_in = rng.uniform(
            cdf.q_lower - 0.8 * tail_width, cdf.q_lower - 1e-3, size=200
        )
        assert np.allclose(z_in, cdf.ppf(cdf.cdf(z_in)), atol=1e-6)


# ------------------------------------------------- non-mutation of input
def test_fit_does_not_mutate_input():
    rng = np.random.default_rng(2026)
    z = rng.standard_normal(2000)
    z_copy = z.copy()
    SemiParametricCDF().fit(z)
    assert np.array_equal(z, z_copy)
