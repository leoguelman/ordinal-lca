"""Ordinal latent class regression.

The model specification in ``docs/model_spec.md`` is the authoritative
contract for shapes and semantics.
"""

from ordinal_lca.diagnostics import DiagnosticsResult, LabelledArray
from ordinal_lca.initialization import make_initial_params, make_restart_initializations
from ordinal_lca.model import OrdinalLCA
from ordinal_lca.preprocessing import PreparedData, SurveyPreprocessor
from ordinal_lca.selection import ClassGridResult, GridSearchFit, fit_class_grid
from ordinal_lca.simulation import SimulatedData, simulate_ordinal_lca
from ordinal_lca.types import (
    FitConfig,
    FitResult,
    ModelDimensions,
    ModelParams,
    RestartResult,
)

__all__ = [
    "FitConfig",
    "FitResult",
    "ClassGridResult",
    "DiagnosticsResult",
    "GridSearchFit",
    "LabelledArray",
    "ModelDimensions",
    "ModelParams",
    "OrdinalLCA",
    "PreparedData",
    "RestartResult",
    "SimulatedData",
    "SurveyPreprocessor",
    "make_initial_params",
    "make_restart_initializations",
    "fit_class_grid",
    "simulate_ordinal_lca",
]

__version__ = "0.1.0"
