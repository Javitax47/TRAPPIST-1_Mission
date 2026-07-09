# -*- coding: utf-8 -*-
"""
Extended physics models for the Legacy interstellar simulation.

These functions are OPTIONAL drop-ins that augment the base simulation with
more realistic (but more complex) physics. They are kept in a separate module
so the legacy base code stays lightweight and deterministic.

Modules
--------
relativistic    — Relativistic rocket equation and time dilation.
ism             — One-dimensional ISM density profile along the TRAPPIST-1 line.
sensitivity      — Parameter-sweep and Monte-Carlo robustness checks.
"""

from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------------------
# 1. Relativistic mechanics
# ---------------------------------------------------------------------------

def lorentz_factor(v):
    """Return the Lorentz factor γ = 1 / sqrt(1 - v²/c²)."""
    beta = abs(v) / 2.998e8
    if beta >= 1.0:
        return np.inf
    return 1.0 / math.sqrt(1.0 - beta * beta)


def solve_v_max_relativistic(m_fuel_accel, m_sail_mass, m_magsail,
                               m_base_struct_payload, m_shield_initial, v_e):
    """Relativistic rocket equation (Marscher's formulation).

    Returns the maximum velocity (m/s) achievable with a given mass ratio
    when the exhaust velocity v_e is non-negligible compared to c.

    The relativistic Tsiolkovsky equation is:
        v/c = tanh((v_e/c) * ln(m0/mf))
    """
    C_LIGHT = 2.998e8
    if m_fuel_accel <= 1e-3:
        return 0.0

    mf = m_base_struct_payload + m_shield_initial + m_sail_mass + m_magsail
    if mf <= 0:
        return np.nan
    m0 = mf + m_fuel_accel
    if m0 <= mf + 1e-6:
        return 0.0

    mass_ratio = m0 / mf
    if mass_ratio <= 1.0:
        return 0.0

    beta_e = v_e / C_LIGHT
    v = C_LIGHT * math.tanh(beta_e * math.log(mass_ratio))

    if not np.isfinite(v) or v >= C_LIGHT or v < 0:
        return np.nan
    return v


def ship_time_to_earth_time(t_earth, v_func, x_total):
    """Convert Earth-frame proper time to ship-frame proper time.

    Uses the approximation τ = ∫ dt / γ(t) along the trajectory.
    For a constant-velocity coast phase this reduces to:
        τ_coast = t_coast / γ(v_cruise)
    """
    gamma = lorentz_factor(v_func)
    if not np.isfinite(gamma) or gamma <= 1.0:
        return t_earth
    return t_earth / gamma


# ---------------------------------------------------------------------------
# 2. ISM density profile
# ---------------------------------------------------------------------------

def ism_density_profile(x, d_trappist):
    """One-dimensional ISM density model along the Earth→TRAPPIST-1 line.

    A simplified three-zone model based on the Local Bubble / Local Cloud
    structure from Redfield & Linsky (2008):

      * 0–3 ly:  Local Bubble, n ≈ 0.005 atoms/cm³  (hot, ionized)
      * 3–10 ly: Local Cloud, n ≈ 0.1 atoms/cm³    (warm, partially ionized)
      * 10–39.6 ly: surrounding ISM, n ≈ 0.3 atoms/cm³ (cold neutral)

    The model is deterministic (no stochastic clouds) and returns the mass
    density in kg/m³ assuming a mean molecular weight of 1.3 amu (helium-corrected
    hydrogen).
    """
    AMU_KG = 1.660539e-27
    MEAN_MASS = 1.3 * AMU_KG  # kg per particle

    x_ly = x / (2.998e8 * 3600 * 24 * 365.25)

    if x_ly < 3.0:
        n = 5e3  # particles/m³  (0.005 /cm³)
    elif x_ly < 10.0:
        n = 1e5  # particles/m³  (0.1 /cm³)
    else:
        n = 3e5  # particles/m³  (0.3 /cm³)

    return n * MEAN_MASS  # kg/m³


# ---------------------------------------------------------------------------
# 3. Sensitivity analysis
# ---------------------------------------------------------------------------

def sensitivity_report(objective_fn, base_params, relative_perturbation=0.05,
                       param_names=None, n_samples=20, seed=42):
    """Run a one-at-a-time sensitivity analysis around a reference point.

    For each parameter, perturb it by ±`relative_perturbation` while holding
    others fixed, and record the change in the objective value.

    Parameters
    ----------
    objective_fn : callable
        The objective function to evaluate (must accept a parameter vector).
    base_params : array-like
        The reference parameter vector.
    relative_perturbation : float
        Fractional perturbation (default 5 %).
    param_names : list[str] or None
        Names for each parameter (used in the output).
    n_samples : int
        Number of samples for the Monte-Carlo robustness check.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'oat' : dict mapping parameter name → (low, high, delta_objective)
        'monte_carlo' : dict with 'mean', 'std', 'min', 'max', 'n_success'
    """
    base_params = np.asarray(base_params, dtype=float)
    n_params = len(base_params)
    if param_names is None:
        param_names = [f'p{i}' for i in range(n_params)]

    base_obj = objective_fn(base_params)

    # One-at-a-time
    oat = {}
    for i, name in enumerate(param_names):
        low = base_params.copy()
        high = base_params.copy()
        delta = abs(base_params[i]) * relative_perturbation
        low[i] -= delta
        high[i] += delta
        obj_low = objective_fn(low)
        obj_high = objective_fn(high)
        oat[name] = (obj_low, obj_high, obj_high - obj_low)

    # Monte-Carlo
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n_samples):
        perturbed = base_params * (1 + rng.normal(0, relative_perturbation, n_params))
        obj = objective_fn(perturbed)
        if np.isfinite(obj):
            results.append(obj)

    if results:
        results = np.array(results)
        mc = {
            'mean': float(np.mean(results)),
            'std': float(np.std(results)),
            'min': float(np.min(results)),
            'max': float(np.max(results)),
            'n_success': int(np.sum(np.isfinite(results))),
        }
    else:
        mc = {'mean': np.nan, 'std': np.nan, 'min': np.nan, 'max': np.nan, 'n_success': 0}

    return {'oat': oat, 'monte_carlo': mc, 'base_objective': base_obj}
