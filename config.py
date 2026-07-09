# -*- coding: utf-8 -*-
"""
Shared configuration for the Interstellar Travel Simulation.

Centralises optimiser hyperparameters, ODE tolerances, and the
``MissionConfig`` dataclass that is threaded through every simulation
function so that we never mutate module-level globals.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Tuple

# ---------------------------------------------------------------------------
# Optimiser hyperparameters (shared by CLI and GUI)
# ---------------------------------------------------------------------------
MAXITER: int = 2000        # was 5000 (CLI) / 150 (GUI)
POPSIZE: int = 60          # was 120 (CLI) / 30 (GUI)
TOL_DE: float = 0.005      # differential_evolution stopping tolerance
MUTATION: Tuple[float, float] = (0.5, 1.0)
RECOMBINATION: float = 0.7
STRATEGY: str = "best1bin"

# ODE solver tolerances (single source of truth)
RTOL_ODE: float = 1e-9
ATOL_ODE: float = 1e-9

# Root-finding tolerances
XTOL_ROOT: float = 1e-3
RTOL_ROOT: float = 1e-6

# Multiprocessing: Windows uses the 'spawn' start method which is unsafe with
# the mutable-global pattern this codebase used to rely on. Pin to 1 worker
# there; on Unix 'fork' is fine and we can use all cores.
WORKERS: int = 1 if platform.system() == "Windows" else -1


# ---------------------------------------------------------------------------
# Mission configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MissionConfig:
    """All per-run tunables in one immutable object.

    Passing this through the call graph replaces the old pattern of mutating
    ``legacy.SHIELD_SAFETY_FACTOR`` / ``legacy.MAX_M_FUEL`` / ``legacy.bounds``
    from the GUI thread, which was unsafe under multiprocessing and made the
    two front-ends diverge.
    """

    use_magsail: bool
    mission_mode: str                 # "1" one-way, "2" round-trip
    shield_factor: float = 1.5
    max_fuel: float = 1e9             # kg, per-leg upper bound for the optimiser
    return_payload: bool = True       # False -> only structure returns (old GUI behaviour)
    min_brake_decel: float = 0.00981  # m/s^2; caller overrides based on use_magsail

    # -- physics extensions (opt-in) -----------------------------------------
    use_relativistic: bool = False    # use relativistic rocket equation
    use_ism_profile: bool = False     # use 1D ISM density profile instead of constant
    include_orbital_insertion: bool = False  # add capture Δv budget at TRAPPIST-1e

    # -- derived helpers -----------------------------------------------------
    @property
    def bounds(self) -> list:
        """Local copy of the optimiser bounds reflecting ``self.max_fuel``."""
        from legacy import MAX_M_MAGSAIL_OPTIMIZATION
        return [
            (1e5, self.max_fuel),
            (100.0, MAX_M_MAGSAIL_OPTIMIZATION),
            (0.0, 0.95),
        ]

    def with_bounds_for(self, use_magsail: bool) -> list:
        """Return 3-param bounds if magsail, else 2-param (fuel, brake-frac)."""
        b = self.bounds
        return b if use_magsail else [b[0], b[2]]
