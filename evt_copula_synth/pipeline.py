"""End-to-end SyntheticDataPipeline orchestrator.

Wires together:
    Stage 1 - MarginalFilter (AR(1)+GJR-GARCH(1,1) Student-t)
    Stage 2 - SemiParametricCDF (GPD tails + empirical/KDE interior)
    Stage 3 - CopulaSimulator (vine or bivariate copula)
            - Numba GARCH simulation kernel for forward path generation.
"""
from __future__ import annotations

import warnings
from typing import List, Literal, Optional

import numpy as np

from evt_copula_synth.copula_simulator import CopulaFamilySpec, CopulaSimulator
from evt_copula_synth.garch_numba import simulate_garch_paths
from evt_copula_synth.marginal_filter import MarginalFilter
from evt_copula_synth.semiparametric_cdf import SemiParametricCDF


class SyntheticDataPipeline:
    """End-to-end synthetic financial data generator.

    Parameters
    ----------
    tail_fraction : float, default 0.10
        Fraction of standardized residuals placed in each GPD tail.
    interior_method : {'empirical', 'kde'}, default 'empirical'
        Interior CDF construction (see :class:`SemiParametricCDF`).
    copula_family_set : 'auto' | 'student' | sequence, default 'auto'
        Family set passed to :class:`CopulaSimulator`.
    copula_criterion : {'aic', 'bic'}, default 'bic'
    fast_mode : bool, default False
        Reduced family set + auto-truncation for vine copulas.
    trunc_lvl : int or None, default None
        Vine tree truncation level (None = auto via fast_mode).
    n_threads : int, default 1
        Threads for copula fitting.
    rescale : bool, default True
        Pass-through to :class:`MarginalFilter`.
    """

    def __init__(
        self,
        tail_fraction: float = 0.10,
        interior_method: Literal["empirical", "kde"] = "empirical",
        copula_family_set: CopulaFamilySpec = "auto",
        copula_criterion: Literal["aic", "bic"] = "bic",
        fast_mode: bool = False,
        trunc_lvl: Optional[int] = None,
        n_threads: int = 1,
        rescale: bool = True,
    ) -> None:
        self.tail_fraction = tail_fraction
        self.interior_method = interior_method
        self.copula_family_set = copula_family_set
        self.copula_criterion = copula_criterion
        self.fast_mode = fast_mode
        self.trunc_lvl = trunc_lvl
        self.n_threads = n_threads
        self.rescale = rescale

        # Populated by .fit():
        self.marginal_filter: Optional[MarginalFilter] = None
        self.semi_cdfs: List[SemiParametricCDF] = []
        self.copula_simulator: Optional[CopulaSimulator] = None
        self.n_assets: Optional[int] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, returns: np.ndarray) -> "SyntheticDataPipeline":
        """Fit all three stages on a ``(T, N)`` log-return matrix."""
        returns = np.asarray(returns, dtype=float)
        if returns.ndim == 1:
            returns = returns.reshape(-1, 1)
        if returns.ndim != 2:
            raise ValueError(
                f"returns must be 1-D or 2-D; got shape {returns.shape}"
            )
        T, N = returns.shape
        self.n_assets = N

        # Stage 1: per-asset AR-GJR-GARCH filter.
        mf = MarginalFilter(rescale=self.rescale).fit(returns)

        # Stage 2: per-asset semiparametric CDF on standardized residuals.
        # NaN at index 0 is filled by MarginalFilter, but the t=0 row is not a
        # valid AR-GARCH residual — drop it so the GPD tails see only true
        # standardized innovations.
        std_resid = mf.std_residuals[1:]  # (T-1, N)
        semi_cdfs: List[SemiParametricCDF] = []
        for i in range(N):
            cdf = SemiParametricCDF(
                tail_fraction=self.tail_fraction,
                interior_method=self.interior_method,
            ).fit(std_resid[:, i])
            semi_cdfs.append(cdf)

        # Stage 3a: transform residuals to uniforms.
        U = np.empty_like(std_resid)
        for i in range(N):
            U[:, i] = semi_cdfs[i].cdf(std_resid[:, i])
        # Stage 3b: fit copula on uniforms.
        cop_sim = CopulaSimulator(
            family_set=self.copula_family_set,
            selection_criterion=self.copula_criterion,
            fast_mode=self.fast_mode,
            trunc_lvl=self.trunc_lvl,
            n_threads=self.n_threads,
        ).fit(U)

        self.marginal_filter = mf
        self.semi_cdfs = semi_cdfs
        self.copula_simulator = cop_sim
        self._fitted = True
        return self

    # ------------------------------------------------------------- simulate
    def simulate(
        self,
        n_samples: int,
        n_trials: int = 1,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Generate synthetic returns of shape ``(n_samples, n_trials, N)``.

        Steps:
            1. Draw ``n_samples * n_trials`` uniform variates from the copula.
            2. Invert each column through its semiparametric CDF to get
               standardized residuals.
            3. Reshape to ``(n_samples, n_trials, N)``.
            4. Run the AR(1)+GJR-GARCH(1,1) Numba kernel forward, seeded with
               the last-observation presample state.
        """
        self._check_fitted()
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1; got {n_samples}.")
        if n_trials < 1:
            raise ValueError(f"n_trials must be >= 1; got {n_trials}.")

        N = self.n_assets
        total = n_samples * n_trials

        # 1. Draw uniform variates from the copula.
        U_sim = self.copula_simulator.simulate(n=total, seed=seed)  # (total, N)

        # 2. Invert through semiparametric marginals.
        Z = np.empty_like(U_sim)
        for i in range(N):
            Z[:, i] = self.semi_cdfs[i].ppf(U_sim[:, i])

        # 3. Reshape to (n_samples, n_trials, N). pyvinecopulib's order along
        # axis 0 is arbitrary — reshaping into trials groups innovations by
        # contiguous blocks, which is fine because they are i.i.d. across the
        # block dimension.
        Z = Z.reshape(n_samples, n_trials, N)

        # 4. Forward GARCH simulation.
        params = np.ascontiguousarray(self.marginal_filter.params, dtype=np.float64)
        presample = np.ascontiguousarray(
            self.marginal_filter.presample, dtype=np.float64
        )
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        synthetic = simulate_garch_paths(Z, params, presample)

        # Sanity: warn if any simulated variance ran away.
        max_abs = float(np.max(np.abs(synthetic)))
        hist_max = float(
            np.max(np.abs(self.marginal_filter.residuals))
        )
        if hist_max > 0 and max_abs > 100 * hist_max:
            warnings.warn(
                f"Simulated returns reach {max_abs:.4g}, more than 100x the "
                f"historical maximum residual ({hist_max:.4g}). The model may "
                "be near-IGARCH; consider shorter horizons.",
                RuntimeWarning,
                stacklevel=2,
            )

        return synthetic

    # ---------------------------------------------------------------- utils
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("SyntheticDataPipeline must be fit before use.")

    def __repr__(self) -> str:
        if not self._fitted:
            return (
                f"SyntheticDataPipeline(tail_fraction={self.tail_fraction}, "
                f"fast_mode={self.fast_mode}, fitted=False)"
            )
        return (
            f"SyntheticDataPipeline(n_assets={self.n_assets}, "
            f"copula={self.copula_simulator!r})"
        )
