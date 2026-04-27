"""evt_copula_synth: EVT-Copula synthetic financial data generator.

Three-stage pipeline:
    Stage 1 - MarginalFilter: AR(1) + GJR-GARCH(1,1) with Student-t innovations.
    Stage 2 - SemiParametricCDF: GPD lower tail | empirical interior | GPD upper tail.
    Stage 3 - CopulaSimulator: Vine copula fit + simulation, inverse marginal transform,
              GARCH filter forward.
"""
from evt_copula_synth.copula_simulator import CopulaSimulator
from evt_copula_synth.marginal_filter import MarginalFilter
from evt_copula_synth.pipeline import SyntheticDataPipeline
from evt_copula_synth.semiparametric_cdf import SemiParametricCDF

__version__ = "0.1.0"
__all__ = [
    "CopulaSimulator",
    "MarginalFilter",
    "SemiParametricCDF",
    "SyntheticDataPipeline",
]
