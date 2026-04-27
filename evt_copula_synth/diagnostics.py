"""Diagnostics: ACF comparison, semiparametric CDF visualization, GPD-fit
exceedance plot, return histograms, and printed parameter summary.

All plotting functions return the ``matplotlib.figure.Figure`` they create
so the caller can display, save, or further annotate it.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


# -------------------------------------------------------------------- ACF
def _acf(x: np.ndarray, n_lags: int) -> np.ndarray:
    """Sample autocorrelation function (lags 0..n_lags inclusive)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    var0 = np.dot(x, x)
    if var0 == 0.0:
        return np.concatenate(([1.0], np.zeros(n_lags)))
    out = np.empty(n_lags + 1)
    out[0] = 1.0
    for k in range(1, n_lags + 1):
        out[k] = np.dot(x[:-k], x[k:]) / var0
    return out


def plot_acf_comparison(
    raw_returns: np.ndarray,
    std_residuals: np.ndarray,
    asset_index: int = 0,
    asset_name: Optional[str] = None,
    n_lags: int = 30,
):
    """Side-by-side ACF plots for a single asset.

    Parameters
    ----------
    raw_returns : np.ndarray, shape (T, N) or (T,)
        Historical log-returns.
    std_residuals : np.ndarray, same shape as ``raw_returns``
        Standardized residuals from :class:`MarginalFilter`.
    asset_index : int
        Column index when the inputs are 2-D.
    asset_name : str, optional
        Used in the figure title.
    n_lags : int
        Number of lags to display.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    raw = np.asarray(raw_returns, dtype=float)
    std = np.asarray(std_residuals, dtype=float)
    if raw.ndim == 2:
        raw = raw[:, asset_index]
    if std.ndim == 2:
        std = std[:, asset_index]

    raw_acf = _acf(raw, n_lags)
    raw_sq_acf = _acf(raw * raw, n_lags)
    std_acf = _acf(std, n_lags)
    std_sq_acf = _acf(std * std, n_lags)
    band = 1.96 / np.sqrt(len(raw))
    lags = np.arange(n_lags + 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    series = [
        ("Raw returns", raw_acf),
        ("Raw returns squared", raw_sq_acf),
        ("Standardized residuals", std_acf),
        ("Std. residuals squared", std_sq_acf),
    ]
    for ax, (title, vals) in zip(axes.flat, series):
        ax.vlines(lags, 0, vals, color="C0", lw=1.5)
        ax.axhline(0.0, color="black", lw=0.6)
        ax.axhline(band, color="red", lw=0.6, ls="--")
        ax.axhline(-band, color="red", lw=0.6, ls="--")
        ax.set_title(title)
        ax.set_ylim(-max(0.3, band * 1.5), max(0.3, band * 1.5) * 1.1)
    for ax in axes[-1, :]:
        ax.set_xlabel("Lag")

    label = asset_name if asset_name is not None else f"asset {asset_index}"
    fig.suptitle(f"ACF comparison — {label}", fontsize=12)
    fig.tight_layout()
    return fig


# ------------------------------------------------------- semiparametric CDF
def plot_semiparametric_cdf(
    semi_cdf,
    residuals: np.ndarray,
    asset_index: int = 0,
    asset_name: Optional[str] = None,
):
    """Three-region CDF plot (lower tail red, interior black, upper tail blue).

    Mirrors the figure in the MATLAB EVT-copula example.
    """
    import matplotlib.pyplot as plt

    z = np.asarray(residuals, dtype=float)
    if z.ndim == 2:
        z = z[:, asset_index]

    q_lo = semi_cdf.q_lower
    q_hi = semi_cdf.q_upper
    lo_z = np.linspace(z.min() - 0.05 * abs(z.min() or 1.0), q_lo, 300)
    mid_z = np.linspace(q_lo, q_hi, 600)
    hi_z = np.linspace(q_hi, z.max() + 0.05 * abs(z.max() or 1.0), 300)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(lo_z, semi_cdf.cdf(lo_z), color="red", lw=1.6, label="GPD lower tail")
    ax.plot(mid_z, semi_cdf.cdf(mid_z), color="black", lw=1.6, label="Interior")
    ax.plot(hi_z, semi_cdf.cdf(hi_z), color="blue", lw=1.6, label="GPD upper tail")
    ax.axvline(q_lo, color="0.6", ls="--", lw=0.8)
    ax.axvline(q_hi, color="0.6", ls="--", lw=0.8)
    ax.axhline(semi_cdf.tail_fraction, color="0.6", ls=":", lw=0.7)
    ax.axhline(1.0 - semi_cdf.tail_fraction, color="0.6", ls=":", lw=0.7)
    ax.set_xlabel("Standardized residual  z")
    ax.set_ylabel("F(z)")
    label = asset_name if asset_name is not None else f"asset {asset_index}"
    ax.set_title(
        f"Semiparametric CDF — {label}  "
        f"(xi_lo={semi_cdf.xi_lower:.3f}, xi_up={semi_cdf.xi_upper:.3f})"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- GPD fit
def plot_gpd_fit(
    semi_cdf,
    residuals: np.ndarray,
    asset_index: int = 0,
    asset_name: Optional[str] = None,
    tail: str = "upper",
):
    """Empirical CDF of exceedances vs. fitted GPD CDF, for the chosen tail."""
    import matplotlib.pyplot as plt
    from scipy.stats import genpareto

    z = np.asarray(residuals, dtype=float)
    if z.ndim == 2:
        z = z[:, asset_index]

    if tail == "upper":
        exc = np.sort(z[z > semi_cdf.q_upper] - semi_cdf.q_upper)
        xi, beta = semi_cdf.xi_upper, semi_cdf.beta_upper
        title = "Upper tail GPD fit"
    elif tail == "lower":
        exc = np.sort(semi_cdf.q_lower - z[z < semi_cdf.q_lower])
        xi, beta = semi_cdf.xi_lower, semi_cdf.beta_lower
        title = "Lower tail GPD fit"
    else:
        raise ValueError(f"tail must be 'upper' or 'lower'; got {tail!r}")

    n = exc.size
    if n == 0:
        raise ValueError("No exceedances to plot.")
    emp_cdf = (np.arange(1, n + 1) - 0.5) / n
    grid = np.linspace(0, exc.max() * 1.05, 400)
    fitted = genpareto.cdf(grid, xi, scale=beta)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(exc, emp_cdf, where="post", color="black",
            label="Empirical CDF of exceedances")
    ax.plot(grid, fitted, color="C3", lw=1.6,
            label=f"GPD(xi={xi:.3f}, beta={beta:.3f})")
    ax.set_xlabel("Exceedance over threshold")
    ax.set_ylabel("CDF")
    label = asset_name if asset_name is not None else f"asset {asset_index}"
    ax.set_title(f"{title} — {label}  ({n} exceedances)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# --------------------------------------------------------- return histograms
def plot_return_histograms(
    historical_returns: np.ndarray,
    synthetic_returns: np.ndarray,
    asset_names: Optional[Sequence[str]] = None,
    bins: int = 60,
):
    """Overlay histograms of historical vs. synthetic returns per asset.

    Parameters
    ----------
    historical_returns : np.ndarray, shape (T, N) or (T,)
    synthetic_returns : np.ndarray, shape (n_samples, n_trials, N) or (n_samples, N)
        Pooled across all trials before plotting.
    asset_names : sequence of str, optional
    bins : int
    """
    import matplotlib.pyplot as plt

    hist = np.asarray(historical_returns, dtype=float)
    if hist.ndim == 1:
        hist = hist.reshape(-1, 1)

    synth = np.asarray(synthetic_returns, dtype=float)
    if synth.ndim == 3:
        n_samples, n_trials, N = synth.shape
        synth = synth.reshape(n_samples * n_trials, N)
    elif synth.ndim == 1:
        synth = synth.reshape(-1, 1)
    elif synth.ndim != 2:
        raise ValueError(
            f"synthetic_returns must be 1, 2, or 3-D; got shape {synth.shape}"
        )
    N = hist.shape[1]
    if synth.shape[1] != N:
        raise ValueError(
            f"asset count mismatch: historical N={N} vs synthetic N={synth.shape[1]}"
        )

    if asset_names is None:
        asset_names = [f"asset {i}" for i in range(N)]
    elif len(asset_names) != N:
        raise ValueError(
            f"asset_names has length {len(asset_names)} but N={N}"
        )

    ncols = min(N, 3)
    nrows = int(np.ceil(N / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), squeeze=False
    )
    for i in range(N):
        ax = axes.flat[i]
        lo = float(min(hist[:, i].min(), synth[:, i].min()))
        hi = float(max(hist[:, i].max(), synth[:, i].max()))
        bin_edges = np.linspace(lo, hi, bins + 1)
        ax.hist(hist[:, i], bins=bin_edges, density=True, alpha=0.55,
                color="C0", label="Historical")
        ax.hist(synth[:, i], bins=bin_edges, density=True, alpha=0.45,
                color="C3", label="Synthetic")
        ax.set_title(asset_names[i])
        ax.set_xlabel("Return")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
    for k in range(N, nrows * ncols):
        axes.flat[k].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- summary
def print_summary(pipeline) -> str:
    """Print and return a multi-line text summary of the fitted pipeline.

    Includes per-asset AR(1) + GJR-GARCH parameters, Student-t DoF, GPD
    shape/scale per tail, and copula type / families / truncation level.
    """
    if not getattr(pipeline, "_fitted", False):
        raise RuntimeError("Pipeline must be fit before printing summary.")

    mf = pipeline.marginal_filter
    cdfs = pipeline.semi_cdfs
    cs = pipeline.copula_simulator
    N = pipeline.n_assets

    lines = []
    lines.append("=" * 88)
    lines.append("EVT-Copula Synthetic Data Pipeline — Fitted Parameters")
    lines.append("=" * 88)

    header = (
        f"{'asset':>5}  {'vol':>5}  {'mu':>10}  {'phi':>8}  {'omega':>10}  "
        f"{'alpha':>7}  {'gamma':>7}  {'beta':>7}  {'nu':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for i in range(N):
        mu, phi, omega, alpha, gamma, beta = mf.params[i]
        nu = mf.nu[i]
        lines.append(
            f"{i:>5}  {mf.vol_model[i]:>5}  {mu:>10.3e}  {phi:>8.4f}  "
            f"{omega:>10.3e}  {alpha:>7.4f}  {gamma:>7.4f}  {beta:>7.4f}  "
            f"{nu:>6.2f}"
        )

    lines.append("")
    lines.append("Semiparametric CDF — GPD tail parameters")
    gpd_header = (
        f"{'asset':>5}  {'q_low':>9}  {'xi_low':>8}  {'beta_low':>9}  "
        f"{'q_high':>9}  {'xi_up':>8}  {'beta_up':>9}"
    )
    lines.append(gpd_header)
    lines.append("-" * len(gpd_header))
    for i in range(N):
        c = cdfs[i]
        lines.append(
            f"{i:>5}  {c.q_lower:>9.4f}  {c.xi_lower:>8.4f}  "
            f"{c.beta_lower:>9.4f}  {c.q_upper:>9.4f}  {c.xi_upper:>8.4f}  "
            f"{c.beta_upper:>9.4f}"
        )

    lines.append("")
    cop = cs.copula
    kind = type(cop).__name__
    lines.append(
        f"Copula:           {kind}   (n_assets = {cs.n_assets})"
    )
    lines.append(
        f"Family set:       {[f.name for f in cs.families]}"
    )
    lines.append(
        f"Trunc. level:     {cs.effective_trunc_lvl}"
    )
    lines.append(
        f"Selection crit.:  {cs.selection_criterion}    fast_mode = {cs.fast_mode}"
    )
    lines.append("=" * 88)

    text = "\n".join(lines)
    print(text)
    return text
