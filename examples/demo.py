"""End-to-end demo: fit the EVT-Copula pipeline on real equity log-returns,
generate synthetic paths, and produce all five diagnostic plots.

Tries to download recent prices for a small basket via ``yfinance``. If the
download fails (offline, rate-limited, etc.) it falls back to two correlated
GBM-style series so the demo is self-contained.

Run::

    python -m examples.demo
    # or
    python examples/demo.py

Outputs:
    examples/figures/acf_<asset>.png
    examples/figures/semiparametric_cdf_<asset>.png
    examples/figures/gpd_upper_<asset>.png
    examples/figures/gpd_lower_<asset>.png
    examples/figures/return_histograms.png
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")  # headless-safe; figures are saved, not shown.
import matplotlib.pyplot as plt
import numpy as np

# Make the package importable when running this file directly.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from evt_copula_synth import SyntheticDataPipeline  # noqa: E402
from evt_copula_synth.diagnostics import (  # noqa: E402
    plot_acf_comparison,
    plot_gpd_fit,
    plot_return_histograms,
    plot_semiparametric_cdf,
    print_summary,
)


TICKERS = ["SPY", "TLT", "GLD"]
START = "2018-01-01"
END = "2024-12-31"
FIGDIR = Path(__file__).resolve().parent / "figures"


# -------------------------------------------------------------------- data
def _download_yfinance() -> tuple[np.ndarray, List[str]]:
    """Download adjusted closes and convert to log-returns.

    Returns
    -------
    returns : (T, N) array of log-returns
    names : list of asset names actually returned (in column order)
    """
    import yfinance as yf

    print(f"[demo] Downloading {TICKERS} from yfinance ...")
    df = yf.download(
        TICKERS,
        start=START,
        end=END,
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        raise RuntimeError("yfinance returned empty data.")
    # Prefer adjusted close.
    if isinstance(df.columns, type(df.columns)) and "Adj Close" in df.columns:
        prices = df["Adj Close"]
    else:
        prices = df.get("Close", df)
    prices = prices.dropna(how="any")
    if prices.shape[0] < 500:
        raise RuntimeError(
            f"yfinance returned only {prices.shape[0]} rows; need more for GARCH."
        )
    log_prices = np.log(prices.values)
    returns = np.diff(log_prices, axis=0)
    names = list(prices.columns)
    return returns, names


def _synthetic_returns(T: int = 3500, seed: int = 20260427) -> tuple[np.ndarray, List[str]]:
    """Three correlated GBM-style series with mild heteroskedasticity."""
    rng = np.random.default_rng(seed)
    N = 3
    rho = np.array([
        [1.0, 0.55, 0.30],
        [0.55, 1.0, 0.40],
        [0.30, 0.40, 1.0],
    ])
    L = np.linalg.cholesky(rho)
    z = rng.standard_normal((T, N)) @ L.T
    # Mild GARCH-like vol shocks: random regime per ~250 days.
    vol_path = np.empty((T, N))
    vol_state = np.array([0.012, 0.011, 0.010])
    for t in range(T):
        if rng.uniform() < 1 / 250:
            vol_state = np.abs(vol_state * rng.uniform(0.7, 1.4, N))
        vol_path[t] = vol_state
    drift = np.array([0.0005, 0.0002, 0.0003])
    returns = drift + vol_path * z
    names = ["SPY-synth", "TLT-synth", "GLD-synth"]
    return returns, names


def load_returns() -> tuple[np.ndarray, List[str]]:
    """yfinance with a graceful synthetic fallback."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _download_yfinance()
    except Exception as exc:  # noqa: BLE001
        print(f"[demo] yfinance download failed ({exc!r}); using synthetic series.")
        return _synthetic_returns()


# -------------------------------------------------------------------- main
def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)

    returns, names = load_returns()
    T, N = returns.shape
    print(f"[demo] Returns: T={T}, N={N}, assets={names}")

    print("[demo] Fitting SyntheticDataPipeline (fast_mode=True) ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        pipe = SyntheticDataPipeline(
            tail_fraction=0.10,
            interior_method="empirical",
            copula_family_set="auto",
            fast_mode=True,
            n_threads=max(os.cpu_count() // 2 or 1, 1),
        ).fit(returns)

    print("[demo] Simulating 1000 paths of length 1000 ...")
    synthetic = pipe.simulate(n_samples=1000, n_trials=1000, seed=42)
    print(f"[demo] Synthetic shape: {synthetic.shape}")

    # Print fitted-parameter summary.
    print_summary(pipe)

    # Per-asset diagnostics.
    for i, name in enumerate(names):
        safe = name.replace("/", "_")
        fig = plot_acf_comparison(
            returns, pipe.marginal_filter.std_residuals,
            asset_index=i, asset_name=name,
        )
        fig.savefig(FIGDIR / f"acf_{safe}.png", dpi=110)
        plt.close(fig)

        fig = plot_semiparametric_cdf(
            pipe.semi_cdfs[i],
            pipe.marginal_filter.std_residuals[1:],  # drop t=0 row
            asset_index=i, asset_name=name,
        )
        fig.savefig(FIGDIR / f"semiparametric_cdf_{safe}.png", dpi=110)
        plt.close(fig)

        for tail in ("upper", "lower"):
            fig = plot_gpd_fit(
                pipe.semi_cdfs[i],
                pipe.marginal_filter.std_residuals[1:],
                asset_index=i, asset_name=name, tail=tail,
            )
            fig.savefig(FIGDIR / f"gpd_{tail}_{safe}.png", dpi=110)
            plt.close(fig)

    # Joint return histograms.
    fig = plot_return_histograms(returns, synthetic, asset_names=names)
    fig.savefig(FIGDIR / "return_histograms.png", dpi=110)
    plt.close(fig)

    print(f"[demo] Wrote diagnostic plots to {FIGDIR}")


if __name__ == "__main__":
    main()
