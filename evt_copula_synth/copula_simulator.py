"""Stage 3: Copula fitting + simulation.

Fits a bivariate copula (``pyvinecopulib.Bicop``) for ``N == 2`` and a vine
copula (``pyvinecopulib.Vinecop``) otherwise, then simulates uniform variates
that preserve the cross-sectional dependence of the input.

Family-set and truncation policy follows the spec:

* ``copula_family_set='auto'`` selects ``FAST_FAMILY_SET`` if ``fast_mode``
  else ``FULL_FAMILY_SET``.
* ``copula_family_set='student'`` forces a single Student-t family (matches
  the MATLAB example for ``N == 2``).
* If ``trunc_lvl`` is provided it always wins; otherwise ``fast_mode``
  auto-selects (3 for N>5, full vine for smaller portfolios).
"""
from __future__ import annotations

from typing import List, Literal, Optional, Sequence, Union

import numpy as np
import pyvinecopulib as pv


FULL_FAMILY_SET: List[pv.BicopFamily] = [
    pv.BicopFamily.student,
    pv.BicopFamily.clayton,
    pv.BicopFamily.gumbel,
    pv.BicopFamily.frank,
    pv.BicopFamily.joe,
    pv.BicopFamily.bb1,
    pv.BicopFamily.bb7,
]

FAST_FAMILY_SET: List[pv.BicopFamily] = [
    pv.BicopFamily.student,
    pv.BicopFamily.clayton,
    pv.BicopFamily.gumbel,
    pv.BicopFamily.frank,
]


# Numerical safety: pyvinecopulib's CDF/PDF can be numerically unstable at
# exact 0 or 1, and our SemiParametricCDF.cdf can produce values right at the
# boundary for residuals beyond a fitted GPD's finite endpoint.
_U_EPS = 1e-10


CopulaFamilySpec = Union[Literal["auto", "student"], Sequence[pv.BicopFamily]]


class CopulaSimulator:
    """Fit a copula on uniform marginals, then simulate uniforms preserving it.

    Parameters
    ----------
    family_set : 'auto' | 'student' | sequence of pv.BicopFamily, default 'auto'
        Per the spec:

        * ``'auto'``: ``FAST_FAMILY_SET`` if ``fast_mode`` else ``FULL_FAMILY_SET``.
        * ``'student'``: a single Student-t copula (matches the MATLAB example).
        * Sequence: user-provided list of ``pv.BicopFamily`` members.
    selection_criterion : {'aic', 'bic'}, default 'bic'
        Used when selecting from a family set.
    fast_mode : bool, default False
        Enables reduced family set + auto-truncation at vine tree level 3
        when ``trunc_lvl`` is not provided.
    trunc_lvl : int or None, default None
        Vine tree truncation level. ``None`` triggers ``fast_mode``'s
        auto-selection (full vine if ``fast_mode=False``).
    n_threads : int, default 1
        Threads used by pyvinecopulib for fitting / simulation.

    Attributes
    ----------
    copula : pv.Bicop or pv.Vinecop
        The fitted copula model.
    n_assets : int
        Dimensionality.
    families : list[pv.BicopFamily]
        The effective family set used.
    effective_trunc_lvl : int
        The truncation level actually applied (vine only; ``1`` for bivariate).
    """

    def __init__(
        self,
        family_set: CopulaFamilySpec = "auto",
        selection_criterion: Literal["aic", "bic"] = "bic",
        fast_mode: bool = False,
        trunc_lvl: Optional[int] = None,
        n_threads: int = 1,
    ) -> None:
        if selection_criterion not in ("aic", "bic"):
            raise ValueError(
                f"selection_criterion must be 'aic' or 'bic'; "
                f"got {selection_criterion!r}"
            )
        if trunc_lvl is not None and trunc_lvl < 1:
            raise ValueError(
                f"trunc_lvl must be >= 1; got {trunc_lvl!r}"
            )
        if n_threads < 1:
            raise ValueError(f"n_threads must be >= 1; got {n_threads!r}")

        self.family_set_spec: CopulaFamilySpec = family_set
        self.selection_criterion: str = selection_criterion
        self.fast_mode: bool = fast_mode
        self.trunc_lvl: Optional[int] = trunc_lvl
        self.n_threads: int = n_threads

        self.copula: Optional[Union[pv.Bicop, pv.Vinecop]] = None
        self.n_assets: Optional[int] = None
        self.families: Optional[List[pv.BicopFamily]] = None
        self.effective_trunc_lvl: Optional[int] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------ fit
    def fit(self, U: np.ndarray) -> "CopulaSimulator":
        """Fit the copula on a ``(T, N)`` matrix of uniform marginals.

        Inputs are clipped to ``[1e-10, 1 - 1e-10]`` to keep pyvinecopulib's
        internal log/quantile transforms finite at the boundary.
        """
        U = np.asarray(U, dtype=float)
        if U.ndim != 2:
            raise ValueError(
                f"U must be 2-D (T, N); got shape {U.shape}"
            )
        if U.shape[0] < 50:
            raise ValueError(
                f"Need at least 50 observations to fit copula; got T={U.shape[0]}."
            )
        if not np.all(np.isfinite(U)):
            raise ValueError("U contains NaN or inf values.")
        if U.min() < 0.0 or U.max() > 1.0:
            raise ValueError(
                f"U must lie in [0, 1]; got min={U.min()}, max={U.max()}."
            )
        U = np.clip(U, _U_EPS, 1.0 - _U_EPS)

        T, N = U.shape
        self.n_assets = N
        families = self._resolve_family_set()
        self.families = families

        if N == 2:
            cop = self._fit_bicop(U, families)
            self.effective_trunc_lvl = 1
        else:
            cop, eff_trunc = self._fit_vinecop(U, families, N)
            self.effective_trunc_lvl = eff_trunc

        self.copula = cop
        self._fitted = True
        return self

    # -------------------------------------------------------- fitting helpers
    def _resolve_family_set(self) -> List[pv.BicopFamily]:
        spec = self.family_set_spec
        if spec == "auto":
            return list(FAST_FAMILY_SET if self.fast_mode else FULL_FAMILY_SET)
        if spec == "student":
            return [pv.BicopFamily.student]
        # User-supplied list.
        families = list(spec)  # type: ignore[arg-type]
        if not families:
            raise ValueError("family_set must be non-empty.")
        return families

    def _fit_bicop(
        self, U: np.ndarray, families: List[pv.BicopFamily]
    ) -> pv.Bicop:
        controls = pv.FitControlsBicop(
            family_set=families,
            selection_criterion=self.selection_criterion,
            num_threads=self.n_threads,
        )
        cop = pv.Bicop(data=U, controls=controls)
        return cop

    def _fit_vinecop(
        self, U: np.ndarray, families: List[pv.BicopFamily], N: int
    ) -> tuple[pv.Vinecop, int]:
        eff_trunc = self._resolve_trunc_lvl(N)
        controls = pv.FitControlsVinecop(
            family_set=families,
            selection_criterion=self.selection_criterion,
            trunc_lvl=eff_trunc,
            preselect_families=True,
            num_threads=self.n_threads,
        )
        cop = pv.Vinecop(data=U, controls=controls)
        return cop, eff_trunc

    def _resolve_trunc_lvl(self, N: int) -> int:
        if self.trunc_lvl is not None:
            return int(self.trunc_lvl)
        if not self.fast_mode:
            return N - 1  # full vine
        if N <= 5:
            return N - 1
        return 3

    # --------------------------------------------------------------- simulate
    def simulate(self, n: int, seed: Optional[int] = None) -> np.ndarray:
        """Draw ``n`` uniform variates from the fitted copula.

        Returns shape ``(n, N)``.
        """
        self._check_fitted()
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}.")
        seeds = [int(seed)] if seed is not None else []
        if isinstance(self.copula, pv.Bicop):
            U = self.copula.simulate(n=n, seeds=seeds)
        else:
            U = self.copula.simulate(n=n, seeds=seeds)
        # Clip just in case the C++ backend returns exact 0/1.
        return np.clip(np.asarray(U, dtype=float), _U_EPS, 1.0 - _U_EPS)

    # ----------------------------------------------------------------- misc
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("CopulaSimulator must be fit before use.")

    def __repr__(self) -> str:
        if not self._fitted:
            return (
                f"CopulaSimulator(family_set={self.family_set_spec!r}, "
                f"fast_mode={self.fast_mode}, fitted=False)"
            )
        kind = "Bicop" if isinstance(self.copula, pv.Bicop) else "Vinecop"
        return (
            f"CopulaSimulator({kind}, n_assets={self.n_assets}, "
            f"trunc_lvl={self.effective_trunc_lvl}, "
            f"families={[f.name for f in self.families]})"
        )
