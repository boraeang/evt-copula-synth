"""Stage 1: Per-asset AR(1) + GJR-GARCH(1,1) filtering with Student-t innovations.

Wraps the ``arch`` library's ARX + GARCH fitter, applies a fallback chain on
convergence failure (GJR-GARCH → GARCH → constant variance), and exposes the
fitted parameters in a fixed layout consumable by the Numba simulation kernel.

Per-asset model::

    r_t   = mu + phi * r_{t-1} + eps_t
    eps_t = sigma_t * z_t,   z_t ~ Student-t(nu) standardized to unit variance
    sigma_t^2 = omega + alpha * eps_{t-1}^2
              + gamma * eps_{t-1}^2 * I[eps_{t-1} < 0]
              + beta  * sigma_{t-1}^2
"""
from __future__ import annotations

import warnings
from typing import List, Optional

import numpy as np
from arch import arch_model
from arch.univariate.base import ARCHModelResult


# Indices into the per-asset 6-tuple parameter vector consumed by garch_numba.
PARAM_NAMES = ("mu", "phi", "omega", "alpha", "gamma", "beta")


class MarginalFilter:
    """Fit per-asset AR(1) + GJR-GARCH(1,1) with Student-t innovations.

    Parameters
    ----------
    rescale : bool, default True
        Pass-through to :func:`arch_model` to allow internal rescaling for
        numerical stability when the input variance is very small (typical
        of log returns expressed as decimals). When arch rescales by a
        factor ``c``, the fitted parameters and residuals are reported on
        the rescaled axis; this class undoes that automatically before
        storing values, so the public attributes are always on the same
        scale as the input ``returns``.
    """

    def __init__(self, rescale: bool = True) -> None:
        self.rescale: bool = rescale

        # Populated by .fit():
        self.fitted_models: List[ARCHModelResult] = []
        self.std_residuals: Optional[np.ndarray] = None  # (T, N)
        self.residuals: Optional[np.ndarray] = None      # (T, N)
        self.cond_var: Optional[np.ndarray] = None       # (T, N)
        # (N, 6): [mu, phi, omega, alpha, gamma, beta]
        self.params: Optional[np.ndarray] = None
        # (N,)
        self.nu: Optional[np.ndarray] = None
        # Last-observation presample state (warm-start for forward simulation):
        # (N, 3) = [r_T, eps_T, var_T].
        self.presample: Optional[np.ndarray] = None
        # Per-asset volatility model used after fallbacks: 'gjr' | 'garch' | 'const'.
        self.vol_model: List[str] = []
        self._fitted: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, returns: np.ndarray) -> "MarginalFilter":
        """Fit the AR(1) + GJR-GARCH(1,1) model per asset.

        Parameters
        ----------
        returns : np.ndarray
            Shape ``(T, N)`` array of log-returns for ``N`` assets.

        Returns
        -------
        self : MarginalFilter
        """
        returns = np.asarray(returns, dtype=float)
        if returns.ndim == 1:
            returns = returns.reshape(-1, 1)
        if returns.ndim != 2:
            raise ValueError(
                f"returns must be 1-D or 2-D; got shape {returns.shape}"
            )
        if not np.all(np.isfinite(returns)):
            raise ValueError("returns contains NaN or inf values.")

        T, N = returns.shape
        if T < 100:
            raise ValueError(
                f"Need at least 100 observations to fit GARCH; got T={T}."
            )

        std_residuals = np.empty((T, N), dtype=float)
        residuals = np.empty((T, N), dtype=float)
        cond_var = np.empty((T, N), dtype=float)
        params = np.zeros((N, 6), dtype=float)
        nu = np.full(N, np.nan, dtype=float)
        presample = np.empty((N, 3), dtype=float)
        vol_model: List[str] = []
        fitted_models: List[ARCHModelResult] = []

        for i in range(N):
            y = returns[:, i]
            res, kind = self._fit_one(y, asset_idx=i)
            fitted_models.append(res)
            vol_model.append(kind)

            # arch with rescale=True multiplies the input by `res.scale`; the
            # fitted parameters, residuals, and conditional volatilities are
            # all reported on the rescaled axis. Undo that here so every
            # public attribute is on the same scale as the input `returns`.
            scale = float(getattr(res, "scale", 1.0))

            mu, phi, omega, alpha, gamma, beta, nu_i = self._extract_params(
                res, kind, scale=scale
            )
            params[i] = (mu, phi, omega, alpha, gamma, beta)
            nu[i] = nu_i

            self._validate_params(omega, alpha, gamma, beta, nu_i, asset_idx=i)

            # Residuals and conditional volatility from arch are on the
            # rescaled axis: divide residuals by `scale` and variances by
            # `scale**2`.
            r = np.asarray(res.resid, dtype=float) / scale
            sigma = np.asarray(res.conditional_volatility, dtype=float) / scale
            v = sigma * sigma

            # arch returns NaN at indices the model couldn't compute (the AR
            # lag at t=0 leaves resid[0] and cv[0] as NaN). Fill those with
            # the unconditional variance / 0 residual so downstream code can
            # operate on a fully populated array; std_residual at t=0 is set
            # to 0 (any value is ill-defined there).
            uncond_var = self._unconditional_variance(omega, alpha, gamma, beta, y)
            v_filled = np.where(np.isnan(v), uncond_var, v)
            r_filled = np.where(np.isnan(r), 0.0, r)
            v_filled = np.maximum(v_filled, 1e-12)
            sd = np.sqrt(v_filled)
            z = r_filled / sd

            residuals[:, i] = r_filled
            cond_var[:, i] = v_filled
            std_residuals[:, i] = z

            # Forward-simulation warm-start uses the LAST observation's state.
            presample[i, 0] = y[-1]              # r_T
            presample[i, 1] = r_filled[-1]       # eps_T
            presample[i, 2] = v_filled[-1]       # sigma_T^2

        self.fitted_models = fitted_models
        self.std_residuals = std_residuals
        self.residuals = residuals
        self.cond_var = cond_var
        self.params = params
        self.nu = nu
        self.presample = presample
        self.vol_model = vol_model
        self._fitted = True
        return self

    # -------------------------------------------------------- fitting helpers
    def _fit_one(
        self, y: np.ndarray, asset_idx: int
    ) -> tuple[ARCHModelResult, str]:
        """Fit the AR-GJR-GARCH model with a fallback chain."""
        if np.var(y) < 1e-20:
            warnings.warn(
                f"Asset {asset_idx} has near-zero variance; falling back to "
                "constant-variance ARX(1).",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._fit_constant(y), "const"

        # Attempt 1: ARX(1) + GJR-GARCH(1,1) Student-t
        try:
            am = arch_model(
                y,
                mean="ARX",
                lags=1,
                vol="GARCH",
                p=1,
                o=1,
                q=1,
                dist="t",
                rescale=self.rescale,
            )
            res = am.fit(disp="off", show_warning=False)
            if res.convergence_flag == 0:
                return res, "gjr"
            warnings.warn(
                f"Asset {asset_idx}: GJR-GARCH did not converge (flag="
                f"{res.convergence_flag}); falling back to plain GARCH(1,1).",
                RuntimeWarning,
                stacklevel=2,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Asset {asset_idx}: GJR-GARCH fit raised {exc!r}; falling "
                "back to plain GARCH(1,1).",
                RuntimeWarning,
                stacklevel=2,
            )

        # Attempt 2: ARX(1) + GARCH(1,1) (no asymmetry term)
        try:
            am = arch_model(
                y,
                mean="ARX",
                lags=1,
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist="t",
                rescale=self.rescale,
            )
            res = am.fit(disp="off", show_warning=False)
            if res.convergence_flag == 0:
                return res, "garch"
            warnings.warn(
                f"Asset {asset_idx}: GARCH did not converge; falling back to "
                "constant variance.",
                RuntimeWarning,
                stacklevel=2,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Asset {asset_idx}: GARCH fit raised {exc!r}; falling back to "
                "constant variance.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Attempt 3: ARX(1) with constant variance.
        return self._fit_constant(y), "const"

    def _fit_constant(self, y: np.ndarray) -> ARCHModelResult:
        am = arch_model(
            y,
            mean="ARX",
            lags=1,
            vol="Constant",
            dist="t",
            rescale=self.rescale,
        )
        return am.fit(disp="off", show_warning=False)

    @staticmethod
    def _extract_params(
        res: ARCHModelResult, kind: str, scale: float = 1.0
    ) -> tuple[float, float, float, float, float, float, float]:
        """Extract parameters and undo any rescaling arch applied internally.

        If arch rescaled the input by a factor ``c`` (i.e., fit on ``c*y``),
        the fitted parameters relate to the rescaled process. To recover
        original-axis parameters:

        * ``mu``           divide by ``c`` (mean is linear in y).
        * ``phi``          unchanged (autoregressive coefficient is scale-invariant).
        * ``omega``        divide by ``c**2`` (variance scales as ``c**2``).
        * ``alpha,gamma,beta`` unchanged (ratios of variances).
        * ``nu``           unchanged (degrees of freedom is dimensionless).
        * ``sigma2`` (constant-variance fallback) divide by ``c**2``.
        """
        p = res.params
        mu = float(p.get("Const", 0.0)) / scale
        phi = float(p.get("y[1]", 0.0))
        nu = float(p.get("nu", np.inf))
        c2 = scale * scale
        if kind == "gjr":
            omega = float(p["omega"]) / c2
            alpha = float(p["alpha[1]"])
            gamma = float(p["gamma[1]"])
            beta = float(p["beta[1]"])
        elif kind == "garch":
            omega = float(p["omega"]) / c2
            alpha = float(p["alpha[1]"])
            gamma = 0.0
            beta = float(p["beta[1]"])
        elif kind == "const":
            # Constant variance: store unconditional variance in omega; no ARCH.
            omega = float(p.get("sigma2", 0.0)) / c2
            alpha = 0.0
            gamma = 0.0
            beta = 0.0
        else:
            raise ValueError(f"Unknown vol kind {kind!r}")
        return mu, phi, omega, alpha, gamma, beta, nu

    @staticmethod
    def _unconditional_variance(
        omega: float, alpha: float, gamma: float, beta: float, y: np.ndarray
    ) -> float:
        """Long-run variance under stationarity, falling back to sample
        variance when the persistence coefficient is non-stationary."""
        persistence = alpha + beta + 0.5 * gamma
        if 0.0 < persistence < 1.0 and omega > 0.0:
            return omega / (1.0 - persistence)
        return float(np.var(y, ddof=0)) or 1.0

    @staticmethod
    def _validate_params(
        omega: float,
        alpha: float,
        gamma: float,
        beta: float,
        nu: float,
        asset_idx: int,
    ) -> None:
        persistence = alpha + beta + 0.5 * gamma
        if persistence >= 1.0:
            warnings.warn(
                f"Asset {asset_idx}: GJR-GARCH non-stationary "
                f"(alpha+beta+gamma/2 = {persistence:.4f} >= 1).",
                RuntimeWarning,
                stacklevel=3,
            )
        if omega <= 0.0 and (alpha + gamma + beta) > 0.0:
            warnings.warn(
                f"Asset {asset_idx}: GARCH intercept omega <= 0.",
                RuntimeWarning,
                stacklevel=3,
            )
        if np.isfinite(nu) and nu <= 2.0:
            warnings.warn(
                f"Asset {asset_idx}: Student-t DoF nu={nu:.3f} <= 2 implies "
                "infinite innovation variance.",
                RuntimeWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------ misc
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("MarginalFilter must be fit before use.")

    def __repr__(self) -> str:
        if not self._fitted:
            return "MarginalFilter(fitted=False)"
        n = self.params.shape[0]
        return (
            f"MarginalFilter(n_assets={n}, "
            f"vol_models={self.vol_model})"
        )
