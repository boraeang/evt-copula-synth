"""Stage 2: Semiparametric marginal CDF (GPD lower tail | interior | GPD upper tail).

This is the Python equivalent of MATLAB's ``paretotails``. The CDF is a piecewise
construction:

* For ``z < q_lower``:  generalized Pareto (GPD) lower-tail survival, scaled by
  ``tail_fraction``.
* For ``q_lower <= z <= q_upper``:  interior CDF — either the rescaled empirical
  CDF with linear interpolation (default, fast) or a KDE-integrated CDF on a
  fine grid.
* For ``z > q_upper``:  GPD upper-tail survival, with the upper-tail probability
  mass equal to ``tail_fraction``.

The two GPD fits use ``scipy.stats.genpareto.fit(y, floc=0)``. Fixing the
location at zero is **required** — exceedances are already measured from the
threshold, and a non-zero location would shift the GPD and produce
discontinuities at the thresholds.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from scipy.stats import genpareto, gaussian_kde


_EPS = 1e-10
_KDE_GRID_SIZE = 1024


class SemiParametricCDF:
    """Piecewise CDF: GPD lower tail | interior | GPD upper tail.

    Parameters
    ----------
    tail_fraction : float, default 0.10
        Fraction of observations placed in each GPD tail. Must satisfy
        ``0 < tail_fraction < 0.5``.
    interior_method : {'empirical', 'kde'}, default 'empirical'
        How to model the interior CDF. ``'empirical'`` uses the rescaled
        empirical CDF with linear interpolation (fast, recommended).
        ``'kde'`` integrates a Gaussian KDE on a fine grid (smoother but
        slower).

    Attributes
    ----------
    q_lower, q_upper : float
        Tail thresholds set to the empirical ``tail_fraction`` and
        ``1 - tail_fraction`` quantiles.
    xi_lower, beta_lower : float
        GPD shape and scale of the lower-tail exceedances.
    xi_upper, beta_upper : float
        GPD shape and scale of the upper-tail exceedances.
    tail_fraction : float
        As supplied at construction.
    """

    def __init__(
        self,
        tail_fraction: float = 0.10,
        interior_method: Literal["empirical", "kde"] = "empirical",
    ) -> None:
        if not (0.0 < tail_fraction < 0.5):
            raise ValueError(
                f"tail_fraction must be in (0, 0.5); got {tail_fraction!r}"
            )
        if interior_method not in ("empirical", "kde"):
            raise ValueError(
                f"interior_method must be 'empirical' or 'kde'; "
                f"got {interior_method!r}"
            )
        self.tail_fraction: float = float(tail_fraction)
        self.interior_method: str = interior_method

        self.q_lower: Optional[float] = None
        self.q_upper: Optional[float] = None
        self.xi_lower: Optional[float] = None
        self.beta_lower: Optional[float] = None
        self.xi_upper: Optional[float] = None
        self.beta_upper: Optional[float] = None

        # Interior interpolation grid (strictly increasing in both x and y),
        # anchored at (q_lower, tail_fraction) and (q_upper, 1 - tail_fraction).
        self._x_grid: Optional[np.ndarray] = None
        self._y_grid: Optional[np.ndarray] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, z: np.ndarray) -> "SemiParametricCDF":
        """Fit the semiparametric CDF to a 1-D sample of standardized residuals.

        Parameters
        ----------
        z : np.ndarray
            1-D array of standardized residuals.

        Returns
        -------
        self : SemiParametricCDF
        """
        z = np.asarray(z, dtype=float).ravel()
        if z.size < 50:
            raise ValueError(
                f"Need at least 50 observations to fit; got {z.size}."
            )
        if not np.all(np.isfinite(z)):
            raise ValueError("Input contains NaN or inf values.")

        tf = self.tail_fraction

        # Tail thresholds — empirical quantiles.
        q_lower = float(np.quantile(z, tf))
        q_upper = float(np.quantile(z, 1.0 - tf))
        if q_upper <= q_lower:
            raise ValueError(
                "Lower and upper tail thresholds collapsed; sample may be "
                "constant or tail_fraction too close to 0.5."
            )

        # Upper tail GPD: exceedances over q_upper.
        upper_exc = z[z > q_upper] - q_upper
        if upper_exc.size < 5:
            raise ValueError(
                f"Too few upper-tail exceedances ({upper_exc.size}); increase "
                "tail_fraction or supply more data."
            )
        xi_upper, _loc_upper, beta_upper = genpareto.fit(upper_exc, floc=0)

        # Lower tail GPD: positive exceedances |q_lower - z| for z < q_lower.
        lower_exc = q_lower - z[z < q_lower]
        if lower_exc.size < 5:
            raise ValueError(
                f"Too few lower-tail exceedances ({lower_exc.size}); increase "
                "tail_fraction or supply more data."
            )
        xi_lower, _loc_lower, beta_lower = genpareto.fit(lower_exc, floc=0)

        self.q_lower = q_lower
        self.q_upper = q_upper
        self.xi_lower = float(xi_lower)
        self.beta_lower = float(beta_lower)
        self.xi_upper = float(xi_upper)
        self.beta_upper = float(beta_upper)

        # Interior interpolation grid.
        if self.interior_method == "empirical":
            self._build_empirical_interior(z)
        else:
            self._build_kde_interior(z)

        self._fitted = True
        return self

    # -------------------------------------------------------- interior fits
    def _build_empirical_interior(self, z: np.ndarray) -> None:
        """Build a piecewise-linear interior CDF anchored to the thresholds.

        Uses observations strictly between the thresholds and assigns each a
        rank-based probability spaced linearly across
        ``(tail_fraction, 1 - tail_fraction)``. Anchors at both thresholds make
        the assembled CDF continuous.
        """
        tf = self.tail_fraction
        # Strictly between thresholds, deduplicated to keep x_grid strictly
        # increasing. Duplicates at the boundary would break np.interp's
        # invertibility.
        interior = np.unique(z[(z > self.q_lower) & (z < self.q_upper)])
        m = interior.size

        if m == 0:
            x_grid = np.array([self.q_lower, self.q_upper], dtype=float)
            y_grid = np.array([tf, 1.0 - tf], dtype=float)
        else:
            ranks = np.arange(1, m + 1, dtype=float) / (m + 1)
            interior_probs = tf + (1.0 - 2.0 * tf) * ranks
            x_grid = np.concatenate(
                ([self.q_lower], interior, [self.q_upper])
            )
            y_grid = np.concatenate(
                ([tf], interior_probs, [1.0 - tf])
            )

        self._x_grid = x_grid
        self._y_grid = y_grid

    def _build_kde_interior(self, z: np.ndarray) -> None:
        """Build the interior CDF by integrating a Gaussian KDE on a fine grid.

        The KDE is fit to **all** residuals (Silverman bandwidth uses the full
        sample), and the cumulative density is anchored to ``tail_fraction``
        at ``q_lower`` and ``1 - tail_fraction`` at ``q_upper`` so the
        composite CDF is continuous at the thresholds.
        """
        tf = self.tail_fraction
        kde = gaussian_kde(z)
        grid = np.linspace(self.q_lower, self.q_upper, _KDE_GRID_SIZE)
        density = kde(grid)
        # Trapezoidal cumulative integration starting at 0.
        widths = np.diff(grid)
        midpoints = 0.5 * (density[:-1] + density[1:])
        increments = widths * midpoints
        cumulative = np.concatenate(([0.0], np.cumsum(increments)))
        total = cumulative[-1]
        if total <= 0.0 or not np.isfinite(total):
            # Degenerate KDE — fall back to linear interp between anchors.
            self._x_grid = np.array([self.q_lower, self.q_upper], dtype=float)
            self._y_grid = np.array([tf, 1.0 - tf], dtype=float)
            return
        # Rescale to span [tf, 1 - tf].
        normalized = cumulative / total
        y_grid = tf + (1.0 - 2.0 * tf) * normalized
        # Pin endpoints exactly.
        y_grid[0] = tf
        y_grid[-1] = 1.0 - tf
        # Ensure strict monotonicity (KDE could be flat in low-density regions).
        y_grid = np.maximum.accumulate(y_grid)
        # If accumulate flattens runs, perturb minimally to keep np.interp
        # invertible. In practice on continuous KDEs this is unnecessary.
        diffs = np.diff(y_grid)
        if np.any(diffs <= 0):
            tiny = np.finfo(float).eps * (1.0 - 2.0 * tf)
            for i in range(1, len(y_grid)):
                if y_grid[i] <= y_grid[i - 1]:
                    y_grid[i] = y_grid[i - 1] + tiny
        self._x_grid = grid
        self._y_grid = y_grid

    # -------------------------------------------------------------- helpers
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("SemiParametricCDF must be fit before use.")

    # ------------------------------------------------------------------ cdf
    def cdf(self, z: np.ndarray) -> np.ndarray:
        """Evaluate F(z) for an array of residuals.

        Vectorized: accepts a numpy array (or scalar) of any shape and returns
        an array of the same shape with values in ``[0, 1]``.
        """
        self._check_fitted()
        z_arr = np.asarray(z, dtype=float)
        scalar_input = z_arr.ndim == 0
        z_flat = np.atleast_1d(z_arr)
        out = np.empty_like(z_flat, dtype=float)

        tf = self.tail_fraction
        q_lo = self.q_lower
        q_hi = self.q_upper

        lower_mask = z_flat < q_lo
        upper_mask = z_flat > q_hi
        interior_mask = ~(lower_mask | upper_mask)

        if lower_mask.any():
            exc = q_lo - z_flat[lower_mask]
            gpd_cdf = genpareto.cdf(exc, self.xi_lower, scale=self.beta_lower)
            out[lower_mask] = tf * (1.0 - gpd_cdf)

        if upper_mask.any():
            exc = z_flat[upper_mask] - q_hi
            gpd_cdf = genpareto.cdf(exc, self.xi_upper, scale=self.beta_upper)
            out[upper_mask] = 1.0 - tf * (1.0 - gpd_cdf)

        if interior_mask.any():
            out[interior_mask] = np.interp(
                z_flat[interior_mask], self._x_grid, self._y_grid
            )

        # Numerical safety: clip to [0, 1].
        np.clip(out, 0.0, 1.0, out=out)

        if scalar_input:
            return out.reshape(())
        return out.reshape(z_arr.shape)

    # ------------------------------------------------------------------ ppf
    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF (quantile function).

        Vectorized: accepts a numpy array (or scalar) of probabilities in
        ``[0, 1]`` and returns the corresponding residuals. Inputs are clipped
        to ``[1e-10, 1 - 1e-10]`` to avoid infinities at exact 0/1 when the
        GPD shape parameter is non-negative.
        """
        self._check_fitted()
        u_arr = np.asarray(u, dtype=float)
        scalar_input = u_arr.ndim == 0
        u_flat = np.atleast_1d(u_arr)
        u_clip = np.clip(u_flat, _EPS, 1.0 - _EPS)
        out = np.empty_like(u_clip, dtype=float)

        tf = self.tail_fraction
        q_lo = self.q_lower
        q_hi = self.q_upper

        lower_mask = u_clip < tf
        upper_mask = u_clip > 1.0 - tf
        interior_mask = ~(lower_mask | upper_mask)

        if lower_mask.any():
            # F(z) = tf * (1 - G_lower(q_lo - z))  =>  z = q_lo - G_lower^{-1}(1 - u/tf)
            prob = 1.0 - u_clip[lower_mask] / tf
            # prob in [0, 1) given u in (0, tf).
            gpd_q = genpareto.ppf(prob, self.xi_lower, scale=self.beta_lower)
            out[lower_mask] = q_lo - gpd_q

        if upper_mask.any():
            # F(z) = 1 - tf * (1 - G_upper(z - q_hi)) => z = q_hi + G_upper^{-1}(1 - (1-u)/tf)
            prob = 1.0 - (1.0 - u_clip[upper_mask]) / tf
            gpd_q = genpareto.ppf(prob, self.xi_upper, scale=self.beta_upper)
            out[upper_mask] = q_hi + gpd_q

        if interior_mask.any():
            # Invert the interior interpolant: u → z via np.interp on (y_grid, x_grid).
            out[interior_mask] = np.interp(
                u_clip[interior_mask], self._y_grid, self._x_grid
            )

        if scalar_input:
            return out.reshape(())
        return out.reshape(u_arr.shape)

    # ----------------------------------------------------------------- repr
    def __repr__(self) -> str:
        if not self._fitted:
            return (
                f"SemiParametricCDF(tail_fraction={self.tail_fraction}, "
                f"interior_method={self.interior_method!r}, fitted=False)"
            )
        return (
            f"SemiParametricCDF(tail_fraction={self.tail_fraction}, "
            f"q_lower={self.q_lower:.4g}, q_upper={self.q_upper:.4g}, "
            f"xi_lower={self.xi_lower:.4g}, beta_lower={self.beta_lower:.4g}, "
            f"xi_upper={self.xi_upper:.4g}, beta_upper={self.beta_upper:.4g})"
        )
