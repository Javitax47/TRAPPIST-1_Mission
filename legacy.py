# -*- coding: utf-8 -*-
"""
Interstellar Travel Simulation to TRAPPIST-1 using Rocket Propulsion and Magnetic Sail (Magsail).
- Incorporates user choice for Magsail and Round Trip.
- Includes Return Trip calculation logic (based on outbound optimization).
"""

import numpy as np
from scipy.optimize import differential_evolution, root_scalar, minimize_scalar
from scipy.integrate import solve_ivp
import warnings
import time
import sys
import math
import traceback
import matplotlib.pyplot as plt

# Shared configuration (optimiser hyperparameters, ODE tolerances, MissionConfig)
from config import (  # noqa: E402
    MissionConfig,
    MAXITER,
    POPSIZE,
    TOL_DE,
    MUTATION,
    RECOMBINATION,
    STRATEGY,
    RTOL_ODE,
    ATOL_ODE,
    WORKERS,
)

# ==============================================================================
# --- Physical Constants & Target ---
# ==============================================================================
D_TRAPPIST = 3.749e17  # Distance to TRAPPIST-1 in meters (~39.6 ly)
V_E = 1.2e7  # Effective exhaust velocity of the engine (m/s) - Speculative
ACCEL = 0.0981  # Propulsive acceleration/deceleration (m/s^2, ~0.01g)
# MIN_BRAKE_DECEL is now defined conditionally in __main__
M_PAYLOAD = 1e6  # Payload mass (kg) - 1000 tonnes
M_STRUCTURE = 1e6  # Structure mass (kg) - 1000 tonnes (Base structural mass, excludes shield/magsail)
M_BASE = M_PAYLOAD + M_STRUCTURE  # Base mass (Payload + Structure)
RHO_ISM = (
    1.6e-22  # Average density of Interstellar Medium (kg/m^3) - Gas component for DRAG
)
RHO_IMPACTORS = 1.2e-23  # kg/m^3 (Upper limit recommended) - Drives ablation

# --- ISM density model selection ---
# "constant" uses the scalar RHO_ISM above. "profile" uses a 1D model from
# physics_extensions.ism_density_profile (Local Bubble / Local Cloud).
ISM_DENSITY_MODEL = "constant"  # or "profile"

# --- Ablative Shield Parameters (PICA-Based Model) ---
R_CYL = 30.0
R_OUTER_RING = 150.0
T_STRUCTURE = 25.0
N_ARMS = 3
T_ARM = 5.0
R_INNER_RING = R_OUTER_RING - T_STRUCTURE
L_ARM = R_INNER_RING - R_CYL
A_CYL = np.pi * R_CYL**2
A_RING = np.pi * (R_OUTER_RING**2 - R_INNER_RING**2)
A_ARM_single = L_ARM * T_ARM
A_ARMS_total = N_ARMS * A_ARM_single
A_SHIELD = A_CYL + A_RING + A_ARMS_total  # ~25850.9 m^2

global SHIELD_SAFETY_FACTOR, MAX_M_FUEL

ETA_ABLATIVE = 30e6  # J/kg (30 MJ/kg) - PICA effective heat capacity (Q*)
SHIELD_SAFETY_FACTOR = 1.5  # Multiplier for initial shield mass calculation.
MAX_M_SHIELD = 5e7  # Maximum *INITIAL* shield mass (kg) - 50 kTonnes
MIN_M_SHIELD_REMAINING = 1.0  # kg - Minimum shield mass before considered exhausted.

# --- Magnetic Sail (Magsail) Parameters ---
C_D_MAG = 1.5  # Magnetic drag coefficient (dimensionless, speculative)
B_COIL_MAX = 15.0  # Max magnetic field at the coil (Tesla)
LINEAR_DENSITY = 100.0  # Effective linear density of coil system (kg/m)
R_COIL_MAX_PHYSICAL = 1.0e5  # Max physical radius of the coil itself (m, 100 km)
MU_0 = 4 * np.pi * 1e-7  # Permeability of free space (T*m/A)

# --- Optimization and Physical Limits ---
V_F_BRAKING = 500.0  # Target final velocity after braking (m/s)
# TRAPPIST-1e orbital parameters for insertion delta-v budget
TRAPPIST1_E_ORBITAL_V = 11.0e3   # orbital velocity at 0.029 AU (m/s)
TRAPPIST1_E_INSERT_DV = 11.5e3   # capture + circularisation delta-v (m/s)
MAX_M_FUEL = (
    1e9  # Maximum total fuel mass (kg) - 300 kTonnes (Per Leg Assumption for now)
)
MAX_M_MAGSAIL_OVERALL = 5e7  # Overall maximum magsail system mass (kg) - 50 kTonnes
MAX_FUEL_BRAKE_FRACTION = 0.95  # Max fuel fraction for braking
SECS_PER_YEAR = 3600 * 24 * 365.25
C_LIGHT = 2.998e8  # Speed of light (m/s)

# --- Cost Constants ---
COST_PER_KG_LAUNCH_USD = 500
COST_PER_KG_PAYLOAD_USD = 50000
COST_PER_KG_STRUCTURE_USD = 10000
COST_PER_KG_SHIELD_USD = 50000
COST_PER_KG_MAGSAIL_USD = 60000
COST_PER_KG_FUEL_USD = 500
COST_RD_INFRASTRUCTURE_TRILLIONS_USD = 20

# Calculate Max Magsail Mass for Optimization Bounds
try:
    MAX_M_MAGSAIL_GEOM = 2 * np.pi * R_COIL_MAX_PHYSICAL * LINEAR_DENSITY
    MAX_M_MAGSAIL_OPTIMIZATION = min(MAX_M_MAGSAIL_OVERALL, MAX_M_MAGSAIL_GEOM)
    MAX_M_MAGSAIL_OPTIMIZATION = max(
        100.0, MAX_M_MAGSAIL_OPTIMIZATION
    )  # Ensure min bound is valid
except:
    MAX_M_MAGSAIL_OPTIMIZATION = MAX_M_MAGSAIL_OVERALL  # Fallback

# Define bounds globally for use in objective function check
# NOTE: These bounds apply to the ONE-WAY trip optimization currently.
bounds = [
    (1e5, MAX_M_FUEL),  # Total Fuel Mass (kg) - For outbound leg
    (100, MAX_M_MAGSAIL_OPTIMIZATION),  # Magsail Mass (kg) - Optimizer param
    (0.0, MAX_FUEL_BRAKE_FRACTION),  # Braking Fuel Fraction - For outbound leg
]

global ode_system_ablation

# ==============================================================================
# --- Helper Functions ---
# ==============================================================================


def calculate_magsail_area(
    m_magsail, velocity, rho_ism, b_coil_max, linear_density, mu_0
):
    if m_magsail <= 1e-3 or linear_density <= 1e-9:
        return 0.0
    try:
        r_coil = m_magsail / (2 * np.pi * linear_density)
        if r_coil <= 0 or not np.isfinite(r_coil):
            return 0.0
        a_coil = np.pi * r_coil**2
    except (OverflowError, ZeroDivisionError):
        return 0.0

    if rho_ism <= 1e-30:
        return a_coil
    min_vel_for_calc = max(abs(velocity), 1.0)

    try:
        log_vel_sq = 2 * np.log(min_vel_for_calc)
        log_denom = np.log(2 * mu_0 * rho_ism) + log_vel_sq
        if log_denom > 700 or not np.isfinite(log_denom):
            return a_coil  # Avoid overflow/invalid log

        log_b_sq = 2 * np.log(b_coil_max) if b_coil_max > 0 else -np.inf
        if not np.isfinite(log_b_sq):
            return a_coil  # Avoid log(0)

        log_pressure_ratio = log_b_sq - log_denom
        if log_pressure_ratio <= np.log(1.0 + 1e-9):
            return a_coil

        exponent = 1.0 / 6.0
        log_r_coil = math.log(r_coil)
        log_r_eff_ideal = log_r_coil + exponent * log_pressure_ratio

        if log_r_eff_ideal > 709.0:
            return np.inf
        r_eff_ideal = math.exp(log_r_eff_ideal)
    except (OverflowError, ValueError, RuntimeWarning, ZeroDivisionError) as e:
        return np.inf

    r_eff = max(r_eff_ideal, r_coil)
    try:
        a_eff = np.pi * r_eff**2
        if not np.isfinite(a_eff):
            return np.inf
    except OverflowError:
        return np.inf
    return a_eff

def solve_v_max(
    m_fuel_accel, m_sail_mass, m_magsail, m_base_struct_payload, m_shield_initial, v_e,
    relativistic=False,
):
    """
    Calculates max velocity achievable via rocket equation.

    Tsiolkovsky (Newtonian) by default. When relativistic=True, uses the
    Marscher relativistic rocket equation which remains valid at high v_e/c.
    """
    if m_fuel_accel <= 1e-3:
        return 0.0

    effective_final_mass_rocket_eq = (
        m_base_struct_payload + m_shield_initial + m_sail_mass + m_magsail
    )
    if effective_final_mass_rocket_eq <= 0:
        return np.nan

    initial_mass_rocket_eq = effective_final_mass_rocket_eq + m_fuel_accel

    if initial_mass_rocket_eq <= effective_final_mass_rocket_eq + 1e-6:
        return 0.0
    if initial_mass_rocket_eq <= 0:
        return np.nan
    if abs(initial_mass_rocket_eq - effective_final_mass_rocket_eq) < 1e-9:
        return 0.0

    try:
        mass_ratio = initial_mass_rocket_eq / effective_final_mass_rocket_eq
        if mass_ratio <= 1.0:
            return 0.0
        if relativistic:
            beta_e = v_e / C_LIGHT
            delta_v = C_LIGHT * np.tanh(beta_e * np.log(mass_ratio))
        else:
            delta_v = v_e * np.log(mass_ratio)
    except (ValueError, OverflowError, RuntimeWarning, ZeroDivisionError):
        return np.nan

    v_max_achieved = delta_v
    if (
        not np.isfinite(v_max_achieved)
        or v_max_achieved >= C_LIGHT
        or v_max_achieved < 0
    ):
        return np.nan
    return v_max_achieved


# --- ODE System and Events ---
def ode_system_ablation(
    t,
    y,
    a_brake_propulsive,
    K_drag_coeff_mag,
    V_E,
    m_final_structure_only,
    m_fuel_brake_available_start,
    RHO_IMPACTORS,
    A_SHIELD,
    ETA_ABLATIVE,
    ism_profile_fn=None,
):
    """ODE system for the braking phase.

    Parameters
    ----------
    ism_profile_fn : callable or None
        If provided, a function ``rho = ism_profile_fn(x)`` returning the local
        ISM density (kg/m^3) at position *x* (m).  When the profile function
        is supplied the ablation rate uses the *local* density instead of the
        constant ``RHO_IMPACTORS``.  The drag coefficient ``K_drag_coeff_mag``
        is still passed in pre-computed (the magsail model does not yet
        support a varying density along the trajectory).
    """
    v, m_total, x, m_shield = y
    current_v = max(0.0, v)
    mass_floor_absolute = m_final_structure_only + MIN_M_SHIELD_REMAINING
    current_m_total = max(m_total, mass_floor_absolute)
    current_m_shield = max(0.0, m_shield)
    m_floor_with_current_shield = m_final_structure_only + max(
        MIN_M_SHIELD_REMAINING, current_m_shield
    )

    # --- Ablación ---
    # Use local ISM density when a profile is supplied, else the constant.
    rho_local = RHO_IMPACTORS
    if ism_profile_fn is not None:
        try:
            rho_local = float(ism_profile_fn(x))
            if not np.isfinite(rho_local) or rho_local < 0:
                rho_local = RHO_IMPACTORS
        except Exception:
            rho_local = RHO_IMPACTORS

    dm_shield_dt = 0.0
    if (
        current_m_shield > MIN_M_SHIELD_REMAINING
        and ETA_ABLATIVE > 1e-9
        and current_v > 1.0
    ):
        try:
            log_v = np.log(current_v)
            log_base_term = np.log(0.5 * rho_local * A_SHIELD / ETA_ABLATIVE)
            if not np.isfinite(log_base_term):
                raise ValueError("Invalid base term for ablation")
            log_ablation_rate = log_base_term + 3 * log_v
            ablation_rate = (
                np.exp(log_ablation_rate) if log_ablation_rate < 700 else np.inf
            )
            if not np.isfinite(ablation_rate):
                ablation_rate = 0.0
            dm_shield_dt = -ablation_rate
        except (ValueError, OverflowError, RuntimeWarning):
            dm_shield_dt = 0.0

    if current_m_shield <= MIN_M_SHIELD_REMAINING:
        dm_shield_dt = 0.0
    elif dm_shield_dt < 0:
        projected_shield_mass_change = dm_shield_dt * 0.1
        if current_m_shield + projected_shield_mass_change < MIN_M_SHIELD_REMAINING:
            required_rate = (MIN_M_SHIELD_REMAINING - current_m_shield) / 0.1
            dm_shield_dt = max(dm_shield_dt, required_rate)

    # --- Consumo de Combustible ---
    dm_fuel_dt = 0.0
    thrust_deceleration = 0.0
    fuel_remaining = max(0.0, current_m_total - m_floor_with_current_shield)
    can_use_fuel = m_fuel_brake_available_start > 1e-6
    use_propulsion = a_brake_propulsive > 1e-9 and V_E > 1e-6

    if fuel_remaining > 1e-6 and can_use_fuel and use_propulsion:
        if current_m_total > 1e-6:
            try:
                thrust_needed = current_m_total * a_brake_propulsive
                mdot_fuel = thrust_needed / V_E
                if not np.isfinite(mdot_fuel) or mdot_fuel < 0:
                    raise ValueError("Invalid fuel rate")
                dm_fuel_dt = -mdot_fuel
                thrust_deceleration = a_brake_propulsive
            except (ValueError, OverflowError, ZeroDivisionError):
                dm_fuel_dt = 0.0
                thrust_deceleration = 0.0
        else:
            dm_fuel_dt = 0.0
            thrust_deceleration = 0.0
    else:
        dm_fuel_dt = 0.0
        thrust_deceleration = 0.0

    # --- Arrastre Magsail ---
    drag_deceleration_mag = 0.0
    if K_drag_coeff_mag > 1e-30 and current_v > 1e-3 and current_m_total > 1e-6:
        try:
            # Usar logaritmos para velocidades altas para evitar overflow en v**2
            if current_v > 1e6:  # Umbral arbitrario, ajustar si es necesario
                log_v_sq = 2 * np.log(current_v)
                log_drag_force = np.log(K_drag_coeff_mag) + log_v_sq
                drag_force = (
                    np.exp(log_drag_force) if log_drag_force < 700 else np.inf
                )  # Evitar overflow en exp()
            else:
                drag_force = K_drag_coeff_mag * current_v**2

            if not np.isfinite(drag_force):
                drag_force = 0.0
            drag_deceleration_mag = drag_force / current_m_total
            # Añadir un límite físico razonable a la deceleración por drag si es necesario
            max_reasonable_drag_decel = (
                0.01 * 9.81
            )  # Ejemplo: 0.01g (ajustar según sea necesario)
            drag_deceleration_mag = min(
                drag_deceleration_mag, max_reasonable_drag_decel
            )
        except (ValueError, OverflowError, ZeroDivisionError, RuntimeWarning):
            drag_deceleration_mag = 0.0

    # --- Derivadas Totales ---
    dv_dt = -thrust_deceleration - drag_deceleration_mag
    # Evitar deriva numérica a velocidad cero
    if current_v <= 1e-3 and abs(dv_dt) < 1e-9:
        dv_dt = 0.0  # Si v es casi 0 y a es casi 0, forzar a=0

    dm_total_dt = dm_fuel_dt + dm_shield_dt

    # Evitar que la masa total baje del suelo absoluto (estructura + escudo mínimo)
    if current_m_total <= mass_floor_absolute:
        dm_total_dt = max(
            0.0, dm_total_dt
        )  # No permitir que la masa disminuya si ya está en el suelo
    elif dm_total_dt < 0:
        # Comprobar si el siguiente paso haría que la masa bajara del suelo
        projected_mass_change = dm_total_dt * 0.1  # Mirar un pequeño paso adelante
        if current_m_total + projected_mass_change < mass_floor_absolute:
            # Ajustar la tasa de cambio para aterrizar exactamente en el suelo
            required_rate = (mass_floor_absolute - current_m_total) / 0.1
            dm_total_dt = max(dm_total_dt, required_rate)  # Usar la tasa menos negativa

    dx_dt = current_v

    return [dv_dt, dm_total_dt, dx_dt, dm_shield_dt]


# --- ODE Events ---
def event_velocity_reaches_final(t, y, *args):
    return y[0] - V_F_BRAKING


event_velocity_reaches_final.terminal = True
event_velocity_reaches_final.direction = -1


def event_shield_exhausted(t, y, *args):
    return y[3] - (MIN_M_SHIELD_REMAINING + 1e-3)  # Buffer


event_shield_exhausted.terminal = True
event_shield_exhausted.direction = -1


def event_fuel_potentially_exhausted(
    t,
    y,
    a_brake_propulsive,
    K_drag_coeff_mag,
    V_E,
    m_final_structure_only,
    m_fuel_brake_available_start,
    RHO_IMPACTORS,
    A_SHIELD,
    ETA_ABLATIVE,
    ism_profile_fn=None,
):
    # Este evento solo es relevante si se está usando propulsión para frenar
    if a_brake_propulsive <= 1e-9 or m_fuel_brake_available_start <= 1e-6:
        return 1.0  # No relevante

    current_m_total = y[1]
    current_m_shield = y[3]
    # La masa si se acaba el combustible es la estructura final + lo que quede de escudo
    mass_if_fuel_gone = m_final_structure_only + max(
        MIN_M_SHIELD_REMAINING, current_m_shield
    )
    # El evento se dispara cuando la masa total está a punto de alcanzar la masa sin combustible
    # Se añade un pequeño buffer (e.g., 1.0 kg) para asegurar que se detecta ANTES de agotarse
    return current_m_total - mass_if_fuel_gone - 1.0  # Trigger 1kg before fuel gone


event_fuel_potentially_exhausted.terminal = True
event_fuel_potentially_exhausted.direction = -1


# ==============================================================================
# --- Simulación Fase de Frenado (MODIFICADA PARA RECIBIR min_brake_decel_req) ---
# ==============================================================================
def calculate_final_braking_phase(
    v_start_brake,
    m_total_at_start_brake,
    m_shield_at_start_brake,
    m_fuel_to_use_initial,
    m_base_structure_payload_mass,
    m_sail_mass,
    m_magsail_mass,
    K_drag_mag,
    a_brake_propulsive,
    v_e,
    v_target_final,
    rho_impactors,
    a_shield_area,
    eta_ablative,
    min_brake_decel_req,
    ism_profile_fn=None,
):
    """
    Simulates the final braking phase using ODE integration.
    Returns dictionary with results including success status.
    m_base_structure_payload_mass: Mass of Structure + Payload for the current leg.
    m_final_structure_only used in ODE will be base+payload+sail+magsail.
    min_brake_decel_req: The minimum deceleration required for this scenario.
    """
    result = {
        "success": False,
        "time": np.inf,
        "distance": np.inf,
        "fuel_used": 0.0,
        "shield_lost": 0.0,
        "final_mass": np.nan,
        "final_shield": np.nan,
        "message": "",
    }

    # --- Input Validation ---
    if v_start_brake < v_target_final - 1e-3:
        if abs(v_start_brake - v_target_final) < 1.0:  # Success if difference is tiny
            result.update(
                {
                    "success": True,
                    "time": 0.0,
                    "distance": 0.0,
                    "fuel_used": 0.0,
                    "shield_lost": 0.0,
                    "final_mass": m_total_at_start_brake,
                    "final_shield": m_shield_at_start_brake,
                    "message": "Start vel approx equals target vel",
                }
            )
            return result
        else:
            result[
                "message"
            ] = f"Start velocity ({v_start_brake:.2e}) already below target velocity ({v_target_final:.2e})"
            return result
    if m_shield_at_start_brake < MIN_M_SHIELD_REMAINING - 1e-6:
        result[
            "message"
        ] = f"Initial shield mass ({m_shield_at_start_brake:.2e}) below minimum ({MIN_M_SHIELD_REMAINING:.2e}) at brake start."
        return result

    m_structure_final_ode = m_base_structure_payload_mass + m_sail_mass + m_magsail_mass
    if m_structure_final_ode <= 0:
        result["message"] = "Invalid non-fuel, non-shield mass <= 0"
        return result

    mass_floor_at_start = m_structure_final_ode + max(
        MIN_M_SHIELD_REMAINING, m_shield_at_start_brake
    )
    if m_total_at_start_brake < mass_floor_at_start - 1.0:  # Tolerate 1kg difference
        result[
            "message"
        ] = f"Inconsistent start mass: Total ({m_total_at_start_brake:.2e}) < Struct+Payload+Sail+Magsail+Shield ({mass_floor_at_start:.2e})"
        return result

    # Handle case where already at target velocity (within tolerance)
    if abs(v_start_brake - v_target_final) < 1e-3:
        result.update(
            {
                "success": True,
                "time": 0.0,
                "distance": 0.0,
                "fuel_used": 0.0,
                "shield_lost": 0.0,
                "final_mass": m_total_at_start_brake,
                "final_shield": m_shield_at_start_brake,
                "message": "Already at target velocity",
            }
        )
        return result

    # --- Check if Braking is Possible (MODIFICADO para usar min_brake_decel_req) ---
    can_brake_propulsively = (
        m_fuel_to_use_initial > 1e-3 and a_brake_propulsive > 1e-9 and v_e > 1e-6
    )
    can_brake_drag_sufficiently = False
    if K_drag_mag > 1e-30:  # Only check drag if drag coefficient is significant
        # Estimate drag deceleration near target velocity using minimum possible mass
        mass_for_drag_check = (
            m_structure_final_ode + MIN_M_SHIELD_REMAINING
        )  # Lowest possible mass
        v_check = max(
            v_target_final * 1.01, v_target_final + 1.0
        )  # Check slightly above target V
        try:
            # Use logs for potentially large velocities
            log_v_check = np.log(v_check)
            log_drag_force = np.log(K_drag_mag) + 2 * log_v_check
            if (
                log_drag_force < 700 and mass_for_drag_check > 1e-9
            ):  # Avoid overflow and division by zero
                drag_force_at_target = np.exp(log_drag_force)
                drag_decel_at_target = drag_force_at_target / mass_for_drag_check
                # *** USA EL NUEVO ARGUMENTO AQUÍ ***
                # Check if drag deceleration meets *at least* the required minimum
                if (
                    drag_decel_at_target >= min_brake_decel_req * 0.999
                ):  # Allow tiny tolerance
                    can_brake_drag_sufficiently = True
            elif (
                log_drag_force >= 700 and mass_for_drag_check > 1e-9
            ):  # If drag force calculation overflows, assume it's very high
                can_brake_drag_sufficiently = True
        except (ValueError, OverflowError, RuntimeWarning, ZeroDivisionError):
            pass  # Ignore errors here, means drag calculation failed, so assume insufficient

    if not can_brake_propulsively and not can_brake_drag_sufficiently:
        # Usa el valor pasado para el mensaje
        result[
            "message"
        ] = f"Braking impossible - No propulsion fuel/params and drag insufficient for required {min_brake_decel_req:.4f} m/s^2 decel."
        return result

    # --- Setup and run ODE solver ---
    y0_brake = [
        v_start_brake,
        m_total_at_start_brake,
        0.0,
        m_shield_at_start_brake,
    ]  # [v, m_total, x, m_shield]
    t_max_integration = 200 * SECS_PER_YEAR  # Generous time limit
    t_span_brake = [0, t_max_integration]
    events_to_track = [event_velocity_reaches_final, event_shield_exhausted]
    if can_brake_propulsively:
        events_to_track.append(event_fuel_potentially_exhausted)

    try:
        sol_brake = solve_ivp(
            fun=ode_system_ablation,
            t_span=t_span_brake,
            y0=y0_brake,
            method="LSODA",
            args=(
                a_brake_propulsive,
                K_drag_mag,
                v_e,
                m_structure_final_ode,
                m_fuel_to_use_initial,
                rho_impactors,
                a_shield_area,
                eta_ablative,
                ism_profile_fn,        # ism_profile_fn (optional, see physics_extensions)
            ),
            events=events_to_track,
            dense_output=True,
            rtol=RTOL_ODE,
            atol=ATOL_ODE,
        )

        # --- Process Solver Results (MODIFICADO para usar can_brake_drag_sufficiently en mensaje) ---
        if (
            not sol_brake.success or sol_brake.status == -1
        ):  # Status -1 means integration step failed
            result[
                "message"
            ] = f"Integrator failed. Status: {sol_brake.status}, Msg: {sol_brake.message}"
            return result

        t_end_brake = sol_brake.t[-1]  # Time integration actually stopped
        termination_reason = "Max integration time reached"  # Default reason
        terminated_by_velocity = False
        final_shield_mass_event = np.nan  # Track if shield event overrides final value

        # Check Velocity Event (Index 0)
        if sol_brake.t_events[0] is not None and len(sol_brake.t_events[0]) > 0:
            t_event_velo = sol_brake.t_events[0][0]
            # Check if this event happened at or before the final integration time
            if (
                t_event_velo <= t_end_brake * (1 + 1e-9) + 1e-6
            ):  # Allow for small numerical differences
                t_end_brake = t_event_velo  # Adjust end time to the event time
                terminated_by_velocity = True
                termination_reason = "Target velocity reached"

        # Check Shield Event (Index 1)
        if sol_brake.t_events[1] is not None and len(sol_brake.t_events[1]) > 0:
            t_event_shield = sol_brake.t_events[1][0]
            if (
                t_event_shield <= t_end_brake * (1 + 1e-9) + 1e-6
            ):  # If shield exhausted before or exactly when target V reached
                termination_reason_shield = "Shield exhausted"
                final_shield_mass_event = MIN_M_SHIELD_REMAINING  # Shield is at minimum
                if (
                    not terminated_by_velocity
                ):  # Shield exhausted *before* reaching target V -> FAILURE
                    result[
                        "message"
                    ] = f"{termination_reason_shield} at t={t_event_shield:.2f}s before target velocity reached."
                    result["final_shield"] = final_shield_mass_event
                    # Get state at the moment shield ran out
                    y_at_shield_event = sol_brake.sol(t_event_shield)
                    result["time"] = t_event_shield
                    result["final_mass"] = y_at_shield_event[
                        1
                    ]  # Mass when shield ran out
                    return result  # Failure
                else:  # Shield ran out *just as* target V was reached (or slightly before but V event was closer)
                    termination_reason += (
                        f" ({termination_reason_shield} at t={t_event_shield:.2f}s)"
                    )
                    t_end_brake = min(
                        t_end_brake, t_event_shield
                    )  # Ensure we use the earliest relevant time

        # Check Fuel Event (Index 2, if tracked)
        idx_fuel_event = 2 if can_brake_propulsively else -1
        if (
            idx_fuel_event != -1
            and sol_brake.t_events[idx_fuel_event] is not None
            and len(sol_brake.t_events[idx_fuel_event]) > 0
        ):
            t_event_fuel = sol_brake.t_events[idx_fuel_event][0]
            if (
                t_event_fuel <= t_end_brake * (1 + 1e-9) + 1e-6
            ):  # Fuel ran out before or exactly when target V reached
                termination_reason_fuel = "Fuel exhausted"
                if (
                    not terminated_by_velocity
                ):  # Fuel exhausted *before* reaching target V
                    termination_reason = (
                        termination_reason_fuel  # Primary reason is fuel exhaustion
                    )
                    # *** USA can_brake_drag_sufficiently AQUÍ ***
                    if (
                        not can_brake_drag_sufficiently
                    ):  # AND drag alone can't finish the job -> FAILURE
                        # El mensaje ahora refleja el req específico
                        result[
                            "message"
                        ] = f"{termination_reason_fuel} at t={t_event_fuel:.2f}s and drag insufficient to reach target velocity (requires {min_brake_decel_req:.4f} m/s^2)."
                        y_at_fuel_event = sol_brake.sol(t_event_fuel)
                        result["time"] = t_event_fuel
                        result["final_mass"] = y_at_fuel_event[1]
                        result["final_shield"] = y_at_fuel_event[3]
                        return result  # Falla correctamente
                    # else: Fuel exhausted, but drag IS sufficient, allow reaching final processing (it will eventually reach target V via drag)
                    # We still need to adjust the end time for accurate state calculation
                    t_end_brake = t_event_fuel  # Set end time to when fuel ran out
                elif (
                    t_event_fuel < t_end_brake * (1 - 1e-9) - 1e-6
                ):  # Fuel ran out just slightly before target V was hit (numerical artifact?)
                    termination_reason += (
                        f" ({termination_reason_fuel} at t={t_event_fuel:.2f}s)"
                    )
                t_end_brake = min(
                    t_end_brake, t_event_fuel
                )  # Adjust end time if fuel ran out first

        # --- Final processing based on termination ---
        if terminated_by_velocity:
            # Get state at the final time (which might have been adjusted by events)
            y_final = sol_brake.sol(t_end_brake)
            v_final, m_total_final, d_final, m_shield_final = y_final

            # Override shield mass if shield exhaustion event occurred near the end
            if np.isfinite(final_shield_mass_event):
                m_shield_final = final_shield_mass_event
            # Ensure shield mass doesn't go below minimum due to numerical issues
            m_shield_final = max(MIN_M_SHIELD_REMAINING, m_shield_final)

            shield_mass_lost = max(0.0, m_shield_at_start_brake - m_shield_final)
            total_mass_lost = max(0.0, m_total_at_start_brake - m_total_final)
            # Fuel used is total mass lost minus shield mass lost (ensure non-negative)
            fuel_mass_used = min(
                m_fuel_to_use_initial, max(0.0, total_mass_lost - shield_mass_lost)
            )

            # Sanity check for negative values
            if (
                d_final < -1e-3
                or t_end_brake < -1e-3
                or fuel_mass_used < -1e-6
                or shield_mass_lost < -1e-6
            ):
                result[
                    "message"
                ] = f"Negative values in ODE braking result: d={d_final:.2e}, t={t_end_brake:.2e}, fuel={fuel_mass_used:.2e}, shield={shield_mass_lost:.2e}"
                return result

            # Success
            result.update(
                {
                    "success": True,
                    "time": t_end_brake,
                    "distance": d_final,
                    "fuel_used": fuel_mass_used,
                    "shield_lost": shield_mass_lost,
                    "final_mass": m_total_final,
                    "final_shield": m_shield_final,
                    "message": termination_reason,
                }
            )
            return result
        else:  # Ended because of max time, or fuel/shield exhausted AND drag insufficient
            # This case is generally a failure unless specifically handled otherwise
            result[
                "message"
            ] = f"Braking ended without reaching target velocity. Reason: {termination_reason}"
            # Record state at the end of integration
            y_end = sol_brake.y[:, -1]  # State at the last time step
            result["time"] = t_end_brake  # Actual time elapsed
            result["final_mass"] = y_end[1]
            result["final_shield"] = max(
                MIN_M_SHIELD_REMAINING, y_end[3]
            )  # Ensure shield mass not below min
            result["distance"] = y_end[2]  # Distance covered
            # Calculate mass lost up to this point
            total_mass_lost_fail = max(0.0, m_total_at_start_brake - y_end[1])
            shield_mass_lost_fail = max(
                0.0, m_shield_at_start_brake - result["final_shield"]
            )
            result["fuel_used"] = min(
                m_fuel_to_use_initial,
                max(0.0, total_mass_lost_fail - shield_mass_lost_fail),
            )
            return result  # Return failure state

    except Exception as e:
        result[
            "message"
        ] = f"Exception during ODE integration/processing: {type(e).__name__} - {e}"
        # traceback.print_exc() # Optional for more detail during debugging
        return result


# ==============================================================================
# --- Main Objective Function (MODIFICADA PARA RECIBIR min_brake_decel_req) ---
# ==============================================================================


def calculate_total_time(params, cfg: MissionConfig):
    """
    Objective function: Calculates total time for ONE-WAY trip.
    Minimizing this function optimizes the outbound leg.

    ``cfg`` is a :class:`MissionConfig` carrying every per-run tunable
    (shield factor, max fuel, magsail flag, mission mode, min brake
    deceleration, and physics-extension flags).
    """
    use_magsail_flag = cfg.use_magsail
    min_brake_decel_req = cfg.min_brake_decel
    mission_mode = cfg.mission_mode
    use_relativistic = getattr(cfg, 'use_relativistic', False)
    use_ism_profile = getattr(cfg, 'use_ism_profile', False)
    include_orbital_insertion = getattr(cfg, 'include_orbital_insertion', False)

    # Import physics extensions only when needed.
    if use_relativistic:
        from physics_extensions import solve_v_max_relativistic as _solve_v_max_rel
    else:
        _solve_v_max_rel = None
    if use_ism_profile:
        from physics_extensions import ism_density_profile as _ism_density_profile
    else:
        _ism_density_profile = None

    def _v_max(fuel, sail, magsail, base, shield, v_e):
        """Dispatch to relativistic or Newtonian rocket equation."""
        if _solve_v_max_rel is not None:
            return _solve_v_max_rel(fuel, sail, magsail, base, shield, v_e)
        return solve_v_max(fuel, sail, magsail, base, shield, v_e)

    # --- START OBJECTIVE FUNCTION ---
    try:  # General try-except block for the whole function

        # *** Interpret parameters based on use_magsail_flag ***
        current_bounds = cfg.with_bounds_for(use_magsail_flag)
        if use_magsail_flag:
            if len(params) != 3:
                return np.inf
            m_fuel_total, m_magsail_param, fuel_brake_fraction = params
        else:
            if len(params) != 2:
                return np.inf
            m_fuel_total, fuel_brake_fraction = params
            m_magsail_param = 0.0

        # *** Validate parameters against bounds ***
        if use_magsail_flag:
            if not (
                current_bounds[0][0] <= m_fuel_total <= current_bounds[0][1]
                and current_bounds[1][0] <= m_magsail_param <= current_bounds[1][1]
                and current_bounds[2][0] <= fuel_brake_fraction <= current_bounds[2][1]
            ):
                return np.inf
        else:
            if not (
                current_bounds[0][0] <= m_fuel_total <= current_bounds[0][1]
                and current_bounds[1][0] <= fuel_brake_fraction <= current_bounds[1][1]
            ):
                return np.inf

        effective_m_magsail = m_magsail_param if use_magsail_flag else 0.0
        if m_fuel_total < 1e3:
            return np.inf
        m_sail_mass = 0.0

        # *** Calculate effective base mass for OUTBOUND leg (includes return fuel if Mode 2) ***
        extra_mass_return_fuel = 0.0
        if mission_mode == "2":
            extra_mass_return_fuel = m_fuel_total
        effective_m_base_payload_struct = M_BASE + extra_mass_return_fuel

        m_fuel_brake = m_fuel_total * fuel_brake_fraction
        m_fuel_accel = m_fuel_total - m_fuel_brake
        if m_fuel_accel <= 1e-3:
            return np.inf

        # --- STEP 1: Estimate Initial Shield Mass ---
        # 1a. Estimate Outbound Energy
        E_total_received_est_outbound = 0.0
        v_max_initial_guess_outbound = _v_max(
            m_fuel_accel,
            m_sail_mass,
            effective_m_magsail,
            effective_m_base_payload_struct,
            0.0,
            V_E,
        )
        if (
            np.isnan(v_max_initial_guess_outbound)
            or v_max_initial_guess_outbound <= V_F_BRAKING + 1.0
        ):
            return np.inf
        # (Estimate outbound distances and energy - logic identical)
        d_accel_est_out = 0.0
        d_coast_est_out = 0.0
        d_brake_est_out = 0.0
        try:
            if ACCEL <= 1e-9:
                raise ValueError("Zero Accel")
            t_accel_est_out = v_max_initial_guess_outbound / ACCEL
            d_accel_est_out = 0.5 * ACCEL * t_accel_est_out**2
            v_start_brake_est_out = max(
                0.8 * v_max_initial_guess_outbound, V_F_BRAKING + 1.0
            )
            A_sail_mag_brake_est_out = calculate_magsail_area(
                effective_m_magsail,
                v_start_brake_est_out,
                RHO_ISM,
                B_COIL_MAX,
                LINEAR_DENSITY,
                MU_0,
            )
            K_drag_brake_est_out = (
                0.5 * C_D_MAG * A_sail_mag_brake_est_out * RHO_ISM
                if np.isfinite(A_sail_mag_brake_est_out)
                and A_sail_mag_brake_est_out > 0
                else 0.0
            )
            K_drag_brake_est_out = (
                K_drag_brake_est_out if np.isfinite(K_drag_brake_est_out) else 0.0
            )
            mass_est_brake_out = (
                effective_m_base_payload_struct + effective_m_magsail + 1e6
            )
            v_avg_brake_est_sq_out = ((v_start_brake_est_out + V_F_BRAKING) / 2.0) ** 2
            avg_accel_brake_est_out = ACCEL + (
                K_drag_brake_est_out * v_avg_brake_est_sq_out
            ) / (mass_est_brake_out + 1e-9)
            avg_accel_brake_est_out = max(1e-9, avg_accel_brake_est_out)
            t_brake_est_crude_out = (
                v_start_brake_est_out - V_F_BRAKING
            ) / avg_accel_brake_est_out
            d_brake_est_crude_out = (
                (v_start_brake_est_out + V_F_BRAKING) / 2.0 * t_brake_est_crude_out
                if np.isfinite(t_brake_est_crude_out)
                else D_TRAPPIST
            )
            d_brake_est_out = max(
                0.0,
                d_brake_est_crude_out
                if np.isfinite(d_brake_est_crude_out)
                else D_TRAPPIST,
            )
            d_brake_est_out = min(
                d_brake_est_out,
                D_TRAPPIST - d_accel_est_out
                if np.isfinite(d_accel_est_out)
                else D_TRAPPIST,
            )
            d_brake_est_out = max(0.0, d_brake_est_out)
            d_coast_est_out = max(0.0, D_TRAPPIST - d_accel_est_out - d_brake_est_out)
            if d_accel_est_out > 0 and v_max_initial_guess_outbound > 0:
                E_part = (
                    (
                        0.125
                        * RHO_IMPACTORS
                        * A_SHIELD
                        / ACCEL
                        * v_max_initial_guess_outbound**4
                    )
                    if (ACCEL > 1e-9 and RHO_IMPACTORS > 0 and A_SHIELD > 0)
                    else 0
                )
                E_total_received_est_outbound += E_part if np.isfinite(E_part) else 0
            if d_coast_est_out > 0:
                E_part = (
                    (
                        0.5
                        * RHO_IMPACTORS
                        * A_SHIELD
                        * v_max_initial_guess_outbound**2
                        * d_coast_est_out
                    )
                    if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                    else 0
                )
                E_total_received_est_outbound += E_part if np.isfinite(E_part) else 0
            if d_brake_est_out > 0:
                E_part = (
                    (
                        0.5
                        * RHO_IMPACTORS
                        * A_SHIELD
                        * ((v_start_brake_est_out**2 + V_F_BRAKING**2) / 2.0)
                        * d_brake_est_out
                    )
                    if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                    else 0
                )
                E_total_received_est_outbound += E_part if np.isfinite(E_part) else 0
            E_total_received_est_outbound = max(0.0, E_total_received_est_outbound)
        except Exception as e_est_out:
            E_total_received_est_outbound = 0.0

        # 1b. Estimate Return Energy (only if Mode 2)
        E_total_received_est_return = 0.0
        # --- Solo se estima energía de vuelta si es Modo 2 ---
        if mission_mode == "2":
            try:
                # --- Base mass for return estimation: Mode 2 uses M_BASE ---
                m_base_return_est = M_BASE
                m_shield_req_ideal_outbound = (
                    E_total_received_est_outbound / ETA_ABLATIVE
                    if ETA_ABLATIVE > 1e-9
                    else 0.0
                )
                m_shield_return_start_est = max(
                    MIN_M_SHIELD_REMAINING, m_shield_req_ideal_outbound * 0.5
                )  # Approx 50% left
                v_max_initial_guess_return = _v_max(
                    m_fuel_accel,
                    m_sail_mass,
                    effective_m_magsail,
                    m_base_return_est,
                    m_shield_return_start_est,
                    V_E,
                )
                if (
                    not np.isnan(v_max_initial_guess_return)
                    and v_max_initial_guess_return > V_F_BRAKING + 1.0
                ):
                    # (Estimate return distances and energy - full logic)
                    d_accel_est_ret = 0.0
                    d_coast_est_ret = 0.0
                    d_brake_est_ret = 0.0
                    if ACCEL <= 1e-9:
                        raise ValueError("Zero Accel Ret")
                    t_accel_est_ret = v_max_initial_guess_return / ACCEL
                    d_accel_est_ret = 0.5 * ACCEL * t_accel_est_ret**2
                    v_start_brake_est_ret = max(
                        0.8 * v_max_initial_guess_return, V_F_BRAKING + 1.0
                    )
                    A_sail_mag_brake_est_ret = calculate_magsail_area(
                        effective_m_magsail,
                        v_start_brake_est_ret,
                        RHO_ISM,
                        B_COIL_MAX,
                        LINEAR_DENSITY,
                        MU_0,
                    )
                    K_drag_brake_est_ret = (
                        0.5 * C_D_MAG * A_sail_mag_brake_est_ret * RHO_ISM
                        if np.isfinite(A_sail_mag_brake_est_ret)
                        and A_sail_mag_brake_est_ret > 0
                        else 0.0
                    )
                    K_drag_brake_est_ret = (
                        K_drag_brake_est_ret
                        if np.isfinite(K_drag_brake_est_ret)
                        else 0.0
                    )
                    mass_est_brake_ret = m_base_return_est + effective_m_magsail + 1e6
                    v_avg_brake_est_sq_ret = (
                        (v_start_brake_est_ret + V_F_BRAKING) / 2.0
                    ) ** 2
                    avg_accel_brake_est_ret = ACCEL + (
                        K_drag_brake_est_ret * v_avg_brake_est_sq_ret
                    ) / (mass_est_brake_ret + 1e-9)
                    avg_accel_brake_est_ret = max(1e-9, avg_accel_brake_est_ret)
                    t_brake_est_crude_ret = (
                        v_start_brake_est_ret - V_F_BRAKING
                    ) / avg_accel_brake_est_ret
                    d_brake_est_crude_ret = (
                        (v_start_brake_est_ret + V_F_BRAKING)
                        / 2.0
                        * t_brake_est_crude_ret
                        if np.isfinite(t_brake_est_crude_ret)
                        else D_TRAPPIST
                    )
                    d_brake_est_ret = max(
                        0.0,
                        d_brake_est_crude_ret
                        if np.isfinite(d_brake_est_crude_ret)
                        else D_TRAPPIST,
                    )
                    d_brake_est_ret = min(
                        d_brake_est_ret,
                        D_TRAPPIST - d_accel_est_ret
                        if np.isfinite(d_accel_est_ret)
                        else D_TRAPPIST,
                    )
                    d_brake_est_ret = max(0.0, d_brake_est_ret)
                    d_coast_est_ret = max(
                        0.0, D_TRAPPIST - d_accel_est_ret - d_brake_est_ret
                    )
                    if d_accel_est_ret > 0 and v_max_initial_guess_return > 0:
                        E_part = (
                            (
                                0.125
                                * RHO_IMPACTORS
                                * A_SHIELD
                                / ACCEL
                                * v_max_initial_guess_return**4
                            )
                            if (ACCEL > 1e-9 and RHO_IMPACTORS > 0 and A_SHIELD > 0)
                            else 0
                        )
                        E_total_received_est_return += (
                            E_part if np.isfinite(E_part) else 0
                        )
                    if d_coast_est_ret > 0:
                        E_part = (
                            (
                                0.5
                                * RHO_IMPACTORS
                                * A_SHIELD
                                * v_max_initial_guess_return**2
                                * d_coast_est_ret
                            )
                            if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                            else 0
                        )
                        E_total_received_est_return += (
                            E_part if np.isfinite(E_part) else 0
                        )
                    if d_brake_est_ret > 0:
                        E_part = (
                            (
                                0.5
                                * RHO_IMPACTORS
                                * A_SHIELD
                                * (
                                    (v_start_brake_est_ret**2 + V_F_BRAKING**2)
                                    / 2.0
                                )
                                * d_brake_est_ret
                            )
                            if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                            else 0
                        )
                        E_total_received_est_return += (
                            E_part if np.isfinite(E_part) else 0
                        )
                    E_total_received_est_return = max(0.0, E_total_received_est_return)
            except Exception as e_est_ret:
                E_total_received_est_return = 0.0

        # 1c. Calculate Total Required Shield Mass
        E_total_received_est = (
            E_total_received_est_outbound + E_total_received_est_return
        )  # Suma energía ida y (si aplica) vuelta estimada
        if ETA_ABLATIVE <= 1e-9:
            return np.inf
        m_shield_req_ideal = E_total_received_est / ETA_ABLATIVE
        m_shield_initial = m_shield_req_ideal * cfg.shield_factor
        m_shield_initial = max(1.0, min(m_shield_initial, MAX_M_SHIELD))

        # --- STEP 2: Recalculate v_max with calculated shield and effective base mass ---
        v_max = _v_max(
            m_fuel_accel,
            m_sail_mass,
            effective_m_magsail,
            effective_m_base_payload_struct,
            m_shield_initial,
            V_E,
        )
        if np.isnan(v_max) or v_max <= V_F_BRAKING + 1.0:
            return np.inf

        # --- STEP 3: Calculate Acceleration Phase and Coast Start State (Outbound) ---
        if ACCEL <= 1e-9:
            return np.inf
        t_accel = v_max / ACCEL
        d_accel = 0.5 * ACCEL * t_accel**2
        loss_accel_est = 0.0
        try:
            loss_accel_est = (
                (0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL)) * v_max**4
                if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and v_max > 1.0
                else 0.0
            )
            loss_accel_est = max(
                0.0, min(loss_accel_est, m_shield_initial - MIN_M_SHIELD_REMAINING)
            )
        except Exception:
            loss_accel_est = 0.0
        m_shield_at_coast_start = max(
            MIN_M_SHIELD_REMAINING, m_shield_initial - loss_accel_est
        )
        m_total_at_coast_start = (
            effective_m_base_payload_struct
            + m_shield_at_coast_start
            + m_sail_mass
            + effective_m_magsail
            + m_fuel_brake
        )
        if m_total_at_coast_start <= 0:
            return np.inf
        A_sail_mag_at_vmax = calculate_magsail_area(
            effective_m_magsail, v_max, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0
        )
        K_drag_coeff_mag_at_vmax = (
            0.5 * C_D_MAG * A_sail_mag_at_vmax * RHO_ISM
            if np.isfinite(A_sail_mag_at_vmax) and A_sail_mag_at_vmax > 0
            else 0.0
        )
        K_drag_coeff_mag_at_vmax = (
            K_drag_coeff_mag_at_vmax if np.isfinite(K_drag_coeff_mag_at_vmax) else 0.0
        )

        # --- STEP 4: Determine v_start_final_brake (Root Finding) ---
        # (La lógica del buscador de raíces aquí permanece igual, usando effective_m_base_payload_struct internamente)
        v_start_final_brake = np.nan
        root_finding_success = False
        warning_message = ""
        root_finding_cache_obj = {}
        if K_drag_coeff_mag_at_vmax <= 1e-30:  # No drag case
            v_start_final_brake = v_max
            root_finding_success = True
            warning_message = "(No coast drag, v_start_brake=v_max)"
            root_finding_cache_obj[v_max] = {
                "t_coast": 0.0,
                "d_coast": 0.0,
                "loss_coast": 0.0,
                "v_start_brake": v_max,
            }
            m_shield_brake_start_no_drag = m_shield_at_coast_start
            m_total_brake_start_no_drag = m_total_at_coast_start
            A_eff_brake_no_drag = calculate_magsail_area(
                effective_m_magsail, v_max, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0
            )
            K_drag_brake_no_drag = (
                0.5 * C_D_MAG * A_eff_brake_no_drag * RHO_ISM
                if np.isfinite(A_eff_brake_no_drag) and A_eff_brake_no_drag > 0
                else 0.0
            )
            K_drag_brake_no_drag = (
                K_drag_brake_no_drag if np.isfinite(K_drag_brake_no_drag) else 0.0
            )
            brake_res_no_drag_obj = calculate_final_braking_phase(
                v_max,
                m_total_brake_start_no_drag,
                m_shield_brake_start_no_drag,
                m_fuel_brake,
                effective_m_base_payload_struct,
                m_sail_mass,
                effective_m_magsail,
                K_drag_brake_no_drag,
                ACCEL,
                V_E,
                V_F_BRAKING,
                RHO_IMPACTORS,
                A_SHIELD,
                ETA_ABLATIVE,
                min_brake_decel_req,
                ism_profile_fn=_ism_density_profile,
            )
            if not brake_res_no_drag_obj or not brake_res_no_drag_obj.get("success"):
                return np.inf
            root_finding_cache_obj[v_max]["brake_res"] = brake_res_no_drag_obj
        else:  # Drag case
            try:
                local_v_max_obj = v_max
                local_d_accel_obj = d_accel
                local_K_coast_obj = K_drag_coeff_mag_at_vmax
                local_m_total_coast_start_obj = m_total_at_coast_start
                local_m_shield_coast_start_obj = m_shield_at_coast_start
                local_fuel_brake_obj = m_fuel_brake
                local_base_obj = effective_m_base_payload_struct
                local_sail_obj = m_sail_mass
                local_magsail_obj = effective_m_magsail
                local_min_brake_req_obj = min_brake_decel_req

                def objective_find_v(v_start_guess):  # Nested objective
                    nonlocal root_finding_cache_obj
                    if not (V_F_BRAKING < v_start_guess < local_v_max_obj + 1.0):
                        return np.inf
                    d_coast_needed = 0.0
                    loss_coast_est = 0.0
                    t_coast_needed = 0.0
                    m_shield_brake_start = local_m_shield_coast_start_obj
                    m_total_brake_start = local_m_total_coast_start_obj
                    if (
                        local_K_coast_obj > 1e-30
                        and v_start_guess < local_v_max_obj - 1e-3
                    ):
                        try:  # Coast calculation...
                            if v_start_guess <= 1e-6:
                                return np.inf
                            v_start_c, v_end_c = local_v_max_obj, v_start_guess
                            ratio = v_start_c / v_end_c
                            if ratio <= 1.0:
                                return np.inf
                            t_coast_est_for_loss = (
                                local_m_total_coast_start_obj / local_K_coast_obj
                            ) * (1.0 / v_end_c - 1.0 / v_start_c)
                            t_coast_est_for_loss = (
                                max(0.0, t_coast_est_for_loss)
                                if np.isfinite(t_coast_est_for_loss)
                                else 0.0
                            )
                            v_avg_coast = (v_start_c + v_end_c) / 2.0
                            power_avg_coast = (
                                0.5 * RHO_IMPACTORS * A_SHIELD * v_avg_coast**3
                                if RHO_IMPACTORS > 0
                                and A_SHIELD > 0
                                and v_avg_coast > 1.0
                                else 0.0
                            )
                            loss_coast_est = (
                                (power_avg_coast / ETA_ABLATIVE) * t_coast_est_for_loss
                                if ETA_ABLATIVE > 1e-9 and t_coast_est_for_loss > 0
                                else 0.0
                            )
                            loss_coast_est = max(
                                0.0,
                                min(
                                    loss_coast_est,
                                    local_m_shield_coast_start_obj
                                    - MIN_M_SHIELD_REMAINING,
                                ),
                            )
                            m_avg_coast = (
                                local_m_total_coast_start_obj - loss_coast_est / 2.0
                            )
                            if m_avg_coast <= 0:
                                return np.inf
                            t_coast_needed = (m_avg_coast / local_K_coast_obj) * (
                                1.0 / v_end_c - 1.0 / v_start_c
                            )
                            d_coast_needed = (m_avg_coast / local_K_coast_obj) * np.log(
                                ratio
                            )
                            if (
                                not (
                                    np.isfinite(d_coast_needed)
                                    and np.isfinite(t_coast_needed)
                                )
                                or d_coast_needed < 0
                                or t_coast_needed < 0
                            ):
                                return np.inf
                            m_shield_brake_start = max(
                                MIN_M_SHIELD_REMAINING,
                                local_m_shield_coast_start_obj - loss_coast_est,
                            )
                            m_total_brake_start = (
                                local_m_total_coast_start_obj - loss_coast_est
                            )
                        except (
                            ValueError,
                            OverflowError,
                            RuntimeWarning,
                            ZeroDivisionError,
                        ):
                            return np.inf
                    if m_shield_brake_start < MIN_M_SHIELD_REMAINING - 1e-9:
                        return np.inf
                    a_eff_brake = calculate_magsail_area(
                        local_magsail_obj,
                        v_start_guess,
                        RHO_ISM,
                        B_COIL_MAX,
                        LINEAR_DENSITY,
                        MU_0,
                    )
                    K_drag_brake = (
                        0.5 * C_D_MAG * a_eff_brake * RHO_ISM
                        if np.isfinite(a_eff_brake) and a_eff_brake > 0
                        else 0.0
                    )
                    if not np.isfinite(K_drag_brake):
                        return np.inf
                    brake_res = calculate_final_braking_phase(
                        v_start_guess,
                        m_total_brake_start,
                        m_shield_brake_start,
                        local_fuel_brake_obj,
                        local_base_obj,
                        local_sail_obj,
                        local_magsail_obj,
                        K_drag_brake,
                        ACCEL,
                        V_E,
                        V_F_BRAKING,
                        RHO_IMPACTORS,
                        A_SHIELD,
                        ETA_ABLATIVE,
                        local_min_brake_req_obj,
                        ism_profile_fn=_ism_density_profile,
                    )
                    if not brake_res or not brake_res.get("success", False):
                        return np.inf
                    d_brake = brake_res["distance"]
                    d_total = local_d_accel_obj + d_coast_needed + d_brake
                    diff = d_total - D_TRAPPIST
                    root_finding_cache_obj[v_start_guess] = {
                        "t_coast": t_coast_needed,
                        "d_coast": d_coast_needed,
                        "loss_coast": loss_coast_est,
                        "brake_res": brake_res,
                        "v_start_brake": v_start_guess,
                    }
                    return diff

                # --- (Root finding execution: brentq + fallback - COMPLETE) ---
                v_low_bound = V_F_BRAKING + 1.0
                v_high_bound = v_max
                if v_low_bound >= v_high_bound - 1e-3:
                    f_high_only = objective_find_v(v_high_bound)
                    if np.isinf(f_high_only):
                        warning_message += "WARN_OBJ: Edge v_high eval failed. "
                    elif abs(f_high_only) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake = v_high_bound
                        root_finding_success = True
                    else:
                        warning_message += (
                            f"WARN_OBJ: Edge failed (diff={f_high_only:.3e}). "
                        )
                else:
                    f_low = objective_find_v(v_low_bound)
                    f_high = objective_find_v(v_high_bound)
                    if np.isinf(f_low) or np.isinf(f_high):
                        if (
                            v_low_bound in root_finding_cache_obj
                            or v_high_bound in root_finding_cache_obj
                        ):
                            warning_message += (
                                "WARN_OBJ: Obj invalid at bound, cache exists. "
                            )
                        else:
                            return np.inf
                    elif abs(f_low) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake = v_low_bound
                        root_finding_success = True
                    elif abs(f_high) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake = v_high_bound
                        root_finding_success = True
                    elif np.sign(f_low) == np.sign(f_high):
                        warning_message += f"WARN_OBJ: No sign change (f_low={f_low:.2e}, f_high={f_high:.2e}). "
                        best_v_cache = None
                        min_diff_cache = np.inf
                        for v_guess, data in root_finding_cache_obj.items():
                            if data is not None and "v_start_brake" in data:
                                diff = abs(objective_find_v(v_guess))
                            if diff < min_diff_cache:
                                min_diff_cache = diff
                                best_v_cache = v_guess
                        if (
                            best_v_cache is not None
                            and min_diff_cache < D_TRAPPIST * 0.025
                        ):
                            v_start_final_brake = best_v_cache
                            root_finding_success = True
                            warning_message += (
                                f" Using best cached val (diff={min_diff_cache:.2e}). "
                            )
                    else:  # Signs differ
                        try:
                            sol_v_start = root_scalar(
                                objective_find_v,
                                bracket=[v_low_bound, v_high_bound],
                                method="brentq",
                                xtol=1e-3,
                                rtol=1e-6,
                            )
                            if sol_v_start.converged:
                                v_start_final_brake = np.clip(
                                    sol_v_start.root, v_low_bound, v_high_bound
                                )
                                root_finding_success = True
                            else:
                                warning_message += "WARN_OBJ: Brentq fail converge. "
                        except (ValueError, RuntimeError) as e_root:
                            warning_message += (
                                f"WARN_OBJ: Brentq err ({type(e_root).__name__}). "
                            )
                if not root_finding_success and (
                    "No sign change" not in warning_message
                    or "Using best cached val" in warning_message
                ):
                    warning_message += "Trying fallback. "
                    try:

                        def min_abs_obj(v):
                            obj_val = objective_find_v(v)
                            return abs(obj_val) if np.isfinite(obj_val) else np.inf

                        min_res = minimize_scalar(
                            min_abs_obj,
                            bounds=[v_low_bound, v_high_bound],
                            method="bounded",
                            options={"xatol": 1e-2},
                        )
                        if min_res.success and min_res.x is not None:
                            final_obj_val_at_min = objective_find_v(min_res.x)
                            if abs(final_obj_val_at_min) < max(D_TRAPPIST * 5e-3, 1.0):
                                v_start_final_brake = np.clip(
                                    min_res.x, v_low_bound, v_high_bound
                                )
                                root_finding_success = True
                                warning_message += (
                                    f"Fallback OK (v={v_start_final_brake:.3e}). "
                                )
                            else:
                                warning_message += (
                                    f"Fallback fail (diff={final_obj_val_at_min:.2e}). "
                                )
                        else:
                            warning_message += "Fallback minimize_scalar failed. "
                    except Exception as e_min:
                        warning_message += f"Fallback err ({type(e_min).__name__}). "
            except Exception as e_find_v:
                return np.inf

        # --- Final check on root finding success ---
        if not root_finding_success or np.isnan(v_start_final_brake):
            best_v_cache = None
            min_diff_cache = np.inf
            for v_guess, data in root_finding_cache_obj.items():
                if data is not None and "v_start_brake" in data:
                    diff = abs(objective_find_v(v_guess))
                if diff < min_diff_cache:
                    min_diff_cache = diff
                    best_v_cache = v_guess
            if best_v_cache is not None and min_diff_cache < D_TRAPPIST * 0.05:
                v_start_final_brake = best_v_cache
                warning_message += f" Used cached result (diff={min_diff_cache:.2e}). "
            if (
                v_start_final_brake not in root_finding_cache_obj
                or root_finding_cache_obj[v_start_final_brake] is None
            ):
                _ = objective_find_v(v_start_final_brake)  # Ensure cache populated
            else:
                return np.inf  # No solution found

        # --- STEP 5: Calculate Final Phases and Total Time using CACHED results ---
        try:
            if (
                v_start_final_brake not in root_finding_cache_obj
                or root_finding_cache_obj[v_start_final_brake] is None
            ):
                return np.inf
            cached_result = root_finding_cache_obj[v_start_final_brake]
            t_coast = cached_result["t_coast"]
            d_coast = cached_result["d_coast"]
            loss_coast_final = cached_result["loss_coast"]
            brake_result_objective = cached_result["brake_res"]
            if not brake_result_objective or not brake_result_objective.get(
                "success", False
            ):
                return np.inf
            t_final_brake = brake_result_objective["time"]
            d_final_brake = brake_result_objective["distance"]
            # Correct coast details for NO DRAG case
            if K_drag_coeff_mag_at_vmax <= 1e-30:
                d_coast = max(0.0, D_TRAPPIST - d_accel - d_final_brake)
                if d_coast > 1e-3:
                    if v_max > 1e-3:
                        t_coast = d_coast / v_max
                    else:
                        t_coast = np.inf
                    if not np.isfinite(t_coast):
                        return np.inf
                    if ETA_ABLATIVE > 1e-9 and v_max > 1.0:
                        power_coast_zero_drag = (
                            0.5 * RHO_IMPACTORS * A_SHIELD * v_max**3
                        )
                        loss_coast_final = max(
                            0.0,
                            min(
                                (power_coast_zero_drag / ETA_ABLATIVE) * t_coast,
                                m_shield_at_coast_start - MIN_M_SHIELD_REMAINING,
                            ),
                        )
                    else:
                        loss_coast_final = 0.0
                else:
                    t_coast = 0.0
                    loss_coast_final = 0.0

            # Final time calculation and checks
            t_total_sec = t_accel + t_coast + t_final_brake
            if not np.isfinite(t_total_sec) or t_total_sec < 0:
                return np.inf
            d_total_calc = d_accel + d_coast + d_final_brake
            dist_diff_frac = (
                abs(d_total_calc - D_TRAPPIST) / D_TRAPPIST
                if D_TRAPPIST > 1
                else abs(d_total_calc - D_TRAPPIST)
            )
            dist_tolerance = 0.05 if "Used cached result" in warning_message else 0.015
            if dist_diff_frac > dist_tolerance:
                return np.inf

            total_shield_lost = (
                loss_accel_est
                + loss_coast_final
                + brake_result_objective.get("shield_lost", 0.0)
            )
            correct_m_shield_final = max(
                MIN_M_SHIELD_REMAINING, m_shield_initial - total_shield_lost
            )
            if correct_m_shield_final <= MIN_M_SHIELD_REMAINING + 1e-3:
                penalty = (MIN_M_SHIELD_REMAINING - correct_m_shield_final + 1.0) * 1e6
                final_time = t_total_sec + penalty
            else:
                final_time = t_total_sec
            if (
                warning_message
                and (
                    "WARN_OBJ:" in warning_message
                    or "Fallback" in warning_message
                    or "Dist mismatch" in warning_message
                    or "Cached" in warning_message
                )
                and not "(No coast drag, v_start_brake=v_max)" in warning_message
            ):
                final_time += 1e3  # Small penalty

            result = final_time if np.isfinite(final_time) else np.inf
            return result
        except Exception as e_final_calc:
            return np.inf
    except Exception as e_outer:
        return np.inf


# ==============================================================================
# --- Placeholder for Rendezvous Leg Simulation ---
# ==============================================================================


def simulate_fixed_distance_leg(
    start_state, fuel_alloc, magsail_mass, target_dist, leg_params
):
    """
    REVISED: Simulates a single leg over a *fixed* distance
    using a *predetermined* flight profile (fuel allocation, etc.).
    Handles legs starting from zero velocity (with acceleration) or legs
    starting at a non-zero velocity (coast/brake only).

    Args:
        start_state (dict): Containing:
            'shield' (float): Initial shield mass for this leg.
            'mass' (float): Initial total mass for this leg.
                            - If accel_fuel > 0, this is mass BEFORE accel burn.
                            - If accel_fuel = 0, this is mass AT THE START of the leg.
            'velocity' (float, optional): Initial velocity. Required if accel_fuel=0.
        fuel_alloc (dict): Containing 'accel' (float) and 'brake' (float).
        magsail_mass (float): Effective magsail mass for this leg.
        target_dist (float): The distance to be covered in this leg.
        leg_params (dict): Containing constants needed for simulation (ACCEL, V_E, etc.
                           and 'min_brake_decel_req', 'M_BASE').

    Returns:
        dict: Containing simulation results including 'time', 'final_mass',
              'final_shield', 'final_velocity', 'fuel_used_brake', 'shield_lost',
              'success', 'message', and detailed phase information if successful.
    """
    result = {
        "time": np.inf,
        "final_mass": np.nan,
        "final_shield": np.nan,
        "final_velocity": np.nan,  # Added final velocity
        "fuel_used_brake": 0.0,
        "shield_lost": np.nan,
        "v_max": np.nan,
        "t_accel": 0.0,
        "d_accel": 0.0,
        "loss_accel": 0.0,
        "v_start_brake": np.nan,
        "t_coast": 0.0,
        "d_coast": 0.0,
        "loss_coast": 0.0,
        "t_brake": 0.0,
        "d_brake": 0.0,
        "loss_brake": 0.0,
        "success": False,
        "message": "Initialization failed",
    }
    try:
        # --- Extract parameters ---
        required_params = [
            "ACCEL",
            "V_E",
            "RHO_IMPACTORS",
            "A_SHIELD",
            "ETA_ABLATIVE",
            "MIN_M_SHIELD_REMAINING",
            "RHO_ISM",
            "B_COIL_MAX",
            "LINEAR_DENSITY",
            "MU_0",
            "C_D_MAG",
            "V_F_BRAKING",
            "M_BASE",
            "min_brake_decel_req",
        ]  # Ensure M_BASE is expected
        for p in required_params:
            if p not in leg_params:
                raise KeyError(f"Missing key in leg_params: {p}")

        ACCEL = leg_params["ACCEL"]
        V_E = leg_params["V_E"]
        RHO_IMPACTORS = leg_params["RHO_IMPACTORS"]
        A_SHIELD = leg_params["A_SHIELD"]
        ETA_ABLATIVE = leg_params["ETA_ABLATIVE"]
        MIN_M_SHIELD_REMAINING = leg_params["MIN_M_SHIELD_REMAINING"]
        RHO_ISM = leg_params["RHO_ISM"]
        B_COIL_MAX = leg_params["B_COIL_MAX"]
        LINEAR_DENSITY = leg_params["LINEAR_DENSITY"]
        MU_0 = leg_params["MU_0"]
        C_D_MAG = leg_params["C_D_MAG"]
        V_F_BRAKING = leg_params["V_F_BRAKING"]
        M_BASE_LEG = leg_params["M_BASE"]
        # <<< Base mass specific to this leg
        MIN_BRAKE_DECEL_EFFECTIVE = leg_params["min_brake_decel_req"]

        m_initial_shield = start_state["shield"]
        m_fuel_accel = fuel_alloc.get("accel", 0.0)
        m_fuel_brake = fuel_alloc.get("brake", 0.0)
        m_sail_mass = 0.0  # Assuming no solar sail

        if m_initial_shield < MIN_M_SHIELD_REMAINING:
            raise ValueError(f"Insuff shield ({m_initial_shield:.3e})")
        if target_dist <= 0:
            raise ValueError("Target distance must be positive.")

        # --- Determine initial state based on accel fuel ---
        v_start_coast_brake = np.nan
        m_shield_at_coast_start = np.nan
        m_total_at_coast_start = np.nan
        dist_remaining = np.nan

        if m_fuel_accel > 1e-3:  # --- CASE: Leg starts with acceleration phase ---
            if "mass" not in start_state:
                raise ValueError("Start mass needed when accel fuel > 0.")
            m_initial_total_before_accel = start_state[
                "mass"
            ]  # For potential consistency check
            v_max = solve_v_max(
                m_fuel_accel,
                m_sail_mass,
                magsail_mass,
                M_BASE_LEG,
                m_initial_shield,
                V_E,
            )
            if np.isnan(v_max) or v_max <= V_F_BRAKING + 1.0:
                raise ValueError(f"v_max failed or too low ({v_max:.3e})")
            result["v_max"] = v_max
            if ACCEL <= 1e-9:
                raise ValueError("Zero acceleration.")
            t_accel = v_max / ACCEL
            d_accel = 0.5 * ACCEL * t_accel**2
            result["t_accel"] = t_accel
            result["d_accel"] = d_accel
            loss_accel = 0.0
            try:
                if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and v_max > 1.0:
                    loss_accel = (
                        0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL)
                    ) * v_max**4
                    loss_accel = max(
                        0.0, min(loss_accel, m_initial_shield - MIN_M_SHIELD_REMAINING)
                    )
            except Exception:
                loss_accel = 0.0
            result["loss_accel"] = loss_accel
            m_shield_after_accel = max(
                MIN_M_SHIELD_REMAINING, m_initial_shield - loss_accel
            )
            if d_accel >= target_dist - 1e-3:  # Target reached during accel
                t_end_accel = np.sqrt(2 * target_dist / ACCEL)
                v_final_accel = ACCEL * t_end_accel
                loss_accel_actual = 0.0
                try:
                    if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and v_final_accel > 1.0:
                        loss_accel_actual = (
                            0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL)
                        ) * v_final_accel**4
                        loss_accel_actual = max(
                            0.0,
                            min(
                                loss_accel_actual,
                                m_initial_shield - MIN_M_SHIELD_REMAINING,
                            ),
                        )
                except Exception:
                    loss_accel_actual = 0.0
                final_shield = max(
                    MIN_M_SHIELD_REMAINING, m_initial_shield - loss_accel_actual
                )
                final_mass = M_BASE_LEG + final_shield + magsail_mass + m_fuel_brake
                result.update(
                    {
                        "time": t_end_accel,
                        "final_mass": final_mass,
                        "final_shield": final_shield,
                        "final_velocity": v_final_accel,
                        "fuel_used_brake": 0.0,
                        "shield_lost": loss_accel_actual,
                        "v_start_brake": np.nan,
                        "t_coast": 0.0,
                        "d_coast": 0.0,
                        "loss_coast": 0.0,
                        "t_brake": 0.0,
                        "d_brake": 0.0,
                        "loss_brake": 0.0,
                        "success": True,
                        "message": "Target reached during accel",
                    }
                )
                return result
            dist_remaining = target_dist - d_accel
            m_shield_at_coast_start = m_shield_after_accel
            m_total_at_coast_start = (
                M_BASE_LEG
                + m_shield_at_coast_start
                + m_sail_mass
                + magsail_mass
                + m_fuel_brake
            )
            v_start_coast_brake = (
                v_max  # Velocity at start of coast/brake phase is v_max
            )
        else:  # --- CASE: Leg starts with NO acceleration phase ---
            if "velocity" not in start_state or not np.isfinite(
                start_state.get("velocity", np.nan)
            ):
                raise ValueError(f"Start velocity required/finite when accel fuel=0.")
            if start_state["velocity"] <= V_F_BRAKING + 1.0:
                raise ValueError(
                    f"Start velocity ({start_state['velocity']:.3e}) must be > V_F_BRAKING when accel fuel=0."
                )
            if "mass" not in start_state:
                raise ValueError("Start mass required when accel fuel=0.")
            v_start_coast_brake = start_state[
                "velocity"
            ]  # Velocity at start of coast/brake phase is given
            m_shield_at_coast_start = m_initial_shield
            m_total_at_coast_start = start_state["mass"]
            expected_mass = (
                M_BASE_LEG
                + m_shield_at_coast_start
                + m_sail_mass
                + magsail_mass
                + m_fuel_brake
            )
            if abs(m_total_at_coast_start - expected_mass) > 1.0:
                print(
                    f"  Warning: Provided start mass ({m_total_at_coast_start:.3e}) inconsistent ({expected_mass:.3e}) for zero-accel leg."
                )
            result["t_accel"] = 0.0
            result["d_accel"] = 0.0
            result["loss_accel"] = 0.0
            result["v_max"] = v_start_coast_brake
            dist_remaining = target_dist

        # --- COMMON PART: Coast/Brake phase calculation ---
        if m_total_at_coast_start <= 0:
            raise ValueError("Invalid mass at coast start.")
        if v_start_coast_brake <= V_F_BRAKING:
            raise ValueError(
                f"Start V for coast/brake ({v_start_coast_brake:.3e}) too low."
            )
        if dist_remaining <= 0:
            raise ValueError("Distance remaining not positive.")

        A_sail_mag_coast = calculate_magsail_area(
            magsail_mass, v_start_coast_brake, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0
        )
        K_drag_coast = (
            0.5 * C_D_MAG * A_sail_mag_coast * RHO_ISM
            if np.isfinite(A_sail_mag_coast) and A_sail_mag_coast > 0
            else 0.0
        )
        K_drag_coast = K_drag_coast if np.isfinite(K_drag_coast) else 0.0

        # 4. Root finding to determine v_start_brake_final for the 'dist_remaining'
        v_start_brake_final = np.nan
        root_finding_success = False
        root_finding_cache = {}
        warning_message_leg = ""
        local_leg_params = leg_params.copy()
        local_m_total_coast_start = m_total_at_coast_start
        local_m_shield_coast_start = m_shield_at_coast_start
        local_K_coast_val = K_drag_coast
        local_v_start_coast_brake_val = v_start_coast_brake
        # Use correct local variable name
        local_dist_remaining = dist_remaining
        local_fuel_brake_val = m_fuel_brake
        local_magsail_mass = magsail_mass

        def objective_find_v_fixed_dist(v_guess):  # Nested objective function
            nonlocal root_finding_cache
            if not (V_F_BRAKING < v_guess < local_v_start_coast_brake_val + 1.0):
                return np.inf
            d_coast_needed = 0.0
            t_coast_needed = 0.0
            loss_coast_est = 0.0
            m_shield_at_brake_start_guess = local_m_shield_coast_start
            m_total_at_brake_start_guess = local_m_total_coast_start
            if (
                local_K_coast_val > 1e-30
                and v_guess < local_v_start_coast_brake_val - 1e-3
            ):
                try:  # Coast calculation...
                    if v_guess <= 1e-6:
                        return np.inf
                    v_start_c, v_end_c = local_v_start_coast_brake_val, v_guess
                    ratio = v_start_c / v_end_c
                    if ratio <= 1.0:
                        return np.inf
                    t_coast_est = (local_m_total_coast_start / local_K_coast_val) * (
                        1.0 / v_end_c - 1.0 / v_start_c
                    )
                    t_coast_est = (
                        max(0.0, t_coast_est) if np.isfinite(t_coast_est) else 0.0
                    )
                    v_avg = (v_start_c + v_end_c) / 2.0
                    power = 0.0
                    if RHO_IMPACTORS > 0 and A_SHIELD > 0 and v_avg > 1.0:
                        power = 0.5 * RHO_IMPACTORS * A_SHIELD * v_avg**3
                    if ETA_ABLATIVE > 1e-9 and t_coast_est > 0 and power > 0:
                        loss_coast_est = (power / ETA_ABLATIVE) * t_coast_est
                        loss_coast_est = max(
                            0.0,
                            min(
                                loss_coast_est,
                                local_m_shield_coast_start - MIN_M_SHIELD_REMAINING,
                            ),
                        )
                    else:
                        loss_coast_est = 0.0
                    m_avg_coast = local_m_total_coast_start - loss_coast_est / 2.0
                    if m_avg_coast <= 0:
                        return np.inf
                    t_coast_needed = (m_avg_coast / local_K_coast_val) * (
                        1.0 / v_end_c - 1.0 / v_start_c
                    )
                    d_coast_needed = (m_avg_coast / local_K_coast_val) * np.log(ratio)
                    if (
                        not (
                            np.isfinite(d_coast_needed) and np.isfinite(t_coast_needed)
                        )
                        or d_coast_needed < 0
                        or t_coast_needed < 0
                    ):
                        return np.inf
                    m_shield_at_brake_start_guess = max(
                        MIN_M_SHIELD_REMAINING,
                        local_m_shield_coast_start - loss_coast_est,
                    )
                    m_total_at_brake_start_guess = (
                        local_m_total_coast_start - loss_coast_est
                    )
                except (ValueError, OverflowError, RuntimeWarning, ZeroDivisionError):
                    return np.inf
            if m_shield_at_brake_start_guess < MIN_M_SHIELD_REMAINING - 1e-9:
                return np.inf
            A_brake = calculate_magsail_area(
                local_magsail_mass, v_guess, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0
            )
            K_brake = (
                0.5 * C_D_MAG * A_brake * RHO_ISM
                if np.isfinite(A_brake) and A_brake > 0
                else 0.0
            )
            if not np.isfinite(K_brake):
                K_brake = 0.0
            brake_res = calculate_final_braking_phase(
                v_guess,
                m_total_at_brake_start_guess,
                m_shield_at_brake_start_guess,
                local_fuel_brake_val,
                local_leg_params["M_BASE"],
                0.0,
                local_magsail_mass,
                K_brake,
                local_leg_params["ACCEL"],
                local_leg_params["V_E"],
                local_leg_params["V_F_BRAKING"],
                local_leg_params["RHO_IMPACTORS"],
                local_leg_params["A_SHIELD"],
                local_leg_params["ETA_ABLATIVE"],
                local_leg_params["min_brake_decel_req"],
            )
            if not brake_res or not brake_res.get("success", False):
                return np.inf
            d_brake = brake_res["distance"]
            d_total_segment = d_coast_needed + d_brake
            diff = d_total_segment - local_dist_remaining
            if not np.isfinite(d_brake) or d_brake < 0:
                return np.inf
            root_finding_cache[v_guess] = {
                "t_coast": t_coast_needed,
                "d_coast": d_coast_needed,
                "loss_coast": loss_coast_est,
                "brake_res": brake_res,
            }
            return diff

        # --- End objective_find_v_fixed_dist ---

        # --- Perform root finding (brentq + fallback) ---
        # <<< CORRECCIÓN NameError: Usa v_start_coast_brake >>>
        v_low = V_F_BRAKING + 1.0
        v_high = v_start_coast_brake
        # (Full root finding logic using objective_find_v_fixed_dist and root_finding_cache)
        if v_low >= v_high - 1e-3:  # Edge case
            f_high_only = objective_find_v_fixed_dist(v_high)
            if np.isinf(f_high_only):
                warning_message_leg += (
                    f"WARN_LEG: Edge v_high ({v_high:.3e}) eval failed. "
                )
            elif abs(f_high_only) < max(local_dist_remaining * 1e-5, 1e-3):
                v_start_brake_final = v_high
                root_finding_success = True
                warning_message_leg += "WARN_LEG: Edge case solved (v_brake=v_start). "
            else:
                warning_message_leg += (
                    f"WARN_LEG: Edge case failed (diff={f_high_only:.3e}). "
                )
        else:  # Normal case
            f_low = objective_find_v_fixed_dist(v_low)
            f_high = objective_find_v_fixed_dist(v_high)
            if np.isinf(f_low) or np.isinf(f_high):
                if v_low in root_finding_cache or v_high in root_finding_cache:
                    warning_message_leg += (
                        "WARN_LEG: Obj invalid at one bound, but cache exists. "
                    )
                else:
                    raise ValueError("Leg root obj invalid at bounds and cache empty.")
            elif abs(f_low) < max(local_dist_remaining * 1e-5, 1e-3):
                v_start_brake_final = v_low
                root_finding_success = True
            elif abs(f_high) < max(local_dist_remaining * 1e-5, 1e-3):
                v_start_brake_final = v_high
                root_finding_success = True
            elif np.sign(f_low) == np.sign(f_high):  # No sign change
                warning_message_leg += f"WARN_LEG: No sign change (f_low={f_low:.2e}, f_high={f_high:.2e}). "
                if root_finding_cache:
                    # Find best cached result if no sign change
                    best_v_guess_no_sign = min(
                        root_finding_cache.keys(),
                        key=lambda v: abs(objective_find_v_fixed_dist(v)),
                    )
                    if (
                        best_v_guess_no_sign is not None
                        and best_v_guess_no_sign in root_finding_cache
                    ):
                        best_diff_no_sign = objective_find_v_fixed_dist(
                            best_v_guess_no_sign
                        )
                        if abs(best_diff_no_sign) < max(
                            local_dist_remaining * 2.5e-2, 1.0
                        ):  # Use if within 2.5% or 1m
                            v_start_brake_final = best_v_guess_no_sign
                            root_finding_success = True
                            warning_message_leg += f" Using best cached val (diff={best_diff_no_sign:.2e}). "
                        # else: Failure handled later
                    # else: Failure handled later
                # else: Failure handled later
            else:  # Signs differ, try brentq
                try:
                    sol = root_scalar(
                        objective_find_v_fixed_dist,
                        bracket=[v_low, v_high],
                        method="brentq",
                        xtol=1e-3,
                        rtol=1e-6,
                    )
                    if sol.converged:
                        v_start_brake_final = np.clip(sol.root, v_low, v_high)
                        root_finding_success = True
                    else:
                        warning_message_leg += "WARN_LEG: Brentq fail converge. "
                except (ValueError, RuntimeError) as e:
                    warning_message_leg += (
                        f"WARN_LEG: Brentq err ({type(e).__name__}). "
                    )

        # Fallback Minimization
        if not root_finding_success and (
            "No sign change" not in warning_message_leg
            or "Using best cached val" in warning_message_leg
        ):
            warning_message_leg += "Trying fallback. "
            try:

                def min_abs_obj_leg(v):
                    obj_val = objective_find_v_fixed_dist(v)
                    return abs(obj_val) if np.isfinite(obj_val) else np.inf

                min_res = minimize_scalar(
                    min_abs_obj_leg,
                    bounds=[v_low, v_high],
                    method="bounded",
                    options={"xatol": 1e-2},
                )
                if min_res.success and min_res.x is not None:
                    final_obj_val_min = objective_find_v_fixed_dist(min_res.x)
                    if abs(final_obj_val_min) < max(
                        local_dist_remaining * 5e-3, 1.0
                    ):  # Relaxed tolerance
                        v_start_brake_final = np.clip(min_res.x, v_low, v_high)
                        root_finding_success = True
                        warning_message_leg += f"Fallback OK (v={v_start_brake_final:.3e}, diff={final_obj_val_min:.2e}). "
                    else:
                        warning_message_leg += f"Fallback fail (fun={min_res.fun:.2e}, diff={final_obj_val_min:.2e}). "
                else:
                    warning_message_leg += "Fallback minimize_scalar failed. "
            except Exception as e:
                warning_message_leg += f"Fallback err ({type(e).__name__}). "

        # Handle final root finding outcome
        if not root_finding_success or np.isnan(v_start_brake_final):
            if root_finding_cache:  # Use best cached if available
                best_v_guess = min(
                    root_finding_cache.keys(),
                    key=lambda v: abs(objective_find_v_fixed_dist(v)),
                )
                if best_v_guess is not None and best_v_guess in root_finding_cache:
                    best_diff = objective_find_v_fixed_dist(best_v_guess)
                    best_rel_error = (
                        abs(best_diff / local_dist_remaining)
                        if local_dist_remaining > 1
                        else abs(best_diff)
                    )
                    if best_rel_error < 0.05:  # Accept if < 5% error
                        print(
                            f"  WARNING (simulate_fixed_distance_leg): Root finding failed ({warning_message_leg}). Using cached v={best_v_guess:.3e} (rel_err={best_rel_error:.2e})."
                        )
                        v_start_brake_final = best_v_guess
                        warning_message_leg += (
                            f" Used cached (rel_err={best_rel_error:.2e})."
                        )
                        # Ensure cache populated for the chosen value
                        if (
                            v_start_brake_final not in root_finding_cache
                            or root_finding_cache[v_start_brake_final] is None
                        ):
                            _ = objective_find_v_fixed_dist(v_start_brake_final)
                    else:
                        raise ValueError(
                            f"Root finding failed, best cached error too high ({best_rel_error:.2e}). {warning_message_leg}"
                        )
                else:
                    raise ValueError(
                        f"Root finding failed, cache empty/invalid? {warning_message_leg}"
                    )
            else:
                raise ValueError(
                    f"Failed to determine v_start_brake for fixed distance leg. Cache empty. {warning_message_leg}"
                )

        result["v_start_brake"] = v_start_brake_final

        # 5. Retrieve final cached results
        # Ensure cache is populated for the final selected v_start_brake_final
        if (
            v_start_brake_final not in root_finding_cache
            or root_finding_cache[v_start_brake_final] is None
        ):
            _ = objective_find_v_fixed_dist(
                v_start_brake_final
            )  # Re-evaluate to populate cache
            # Check if it's STILL not populated (means evaluation failed)
            if v_start_brake_final not in root_finding_cache:
                raise ValueError("Cache not populated after final attempt.")

        final_cached_data = root_finding_cache[v_start_brake_final]
        t_coast = final_cached_data["t_coast"]
        d_coast = final_cached_data["d_coast"]
        loss_coast = final_cached_data["loss_coast"]
        brake_res_final = final_cached_data["brake_res"]

        # --- Final Aggregation ---
        result["t_coast"] = t_coast
        result["d_coast"] = d_coast
        result["loss_coast"] = loss_coast
        result["t_brake"] = brake_res_final["time"]
        result["d_brake"] = brake_res_final["distance"]
        result["loss_brake"] = brake_res_final["shield_lost"]
        result["fuel_used_brake"] = brake_res_final["fuel_used"]
        result["final_mass"] = brake_res_final["final_mass"]
        result["final_shield"] = brake_res_final["final_shield"]
        result[
            "final_velocity"
        ] = V_F_BRAKING  # Assumes braking succeeded and reached target

        total_time = result["t_accel"] + result["t_coast"] + result["t_brake"]
        total_dist_calc = result["d_accel"] + result["d_coast"] + result["d_brake"]
        total_shield_lost = (
            result["loss_accel"] + result["loss_coast"] + result["loss_brake"]
        )

        # Final sanity check on distance
        dist_diff_final = abs(total_dist_calc - target_dist)
        relative_dist_error = (
            dist_diff_final / target_dist if target_dist > 1 else dist_diff_final
        )
        dist_tolerance = 0.01 if "Used cached" not in warning_message_leg else 0.025
        if relative_dist_error > dist_tolerance:
            raise ValueError(
                f"Final distance mismatch > {dist_tolerance*100:.1f}% ({relative_dist_error*100:.3f}%). d_calc={total_dist_calc:.4e}. {warning_message_leg}"
            )
        elif relative_dist_error > 1e-4:
            warning_message_leg += (
                f" FinalDistWarn({relative_dist_error*100:.3f}% err)."
            )

        # Final shield check
        if result["final_shield"] < MIN_M_SHIELD_REMAINING - 1e-6:
            raise ValueError(f"Final shield {result['final_shield']:.3e} < min.")

        result.update(
            {
                "time": total_time,
                "shield_lost": total_shield_lost,
                "success": True,
                "message": f"Fixed distance leg successful.{warning_message_leg}",
            }
        )
        return result

    except Exception as e:
        detailed_error = traceback.format_exc()
        result[
            "message"
        ] = f"Error in simulate_fixed_distance_leg: {type(e).__name__} - {e}\nTraceback:\n{detailed_error}"
        result["success"] = False
        for key in result.keys():
            if isinstance(result[key], (int, float)) and not isinstance(
                result[key], bool
            ):
                if result[key] != 0.0:
                    result[key] = np.nan
        return result

# ==============================================================================
# --- NEW FUNCTION TO GENERATE DATA FOR PLOTS (CORRECTED) ---
# ==============================================================================
def generate_plot_data(optimal_params, sim_results, constants, use_magsail, mission_mode,
                       cfg: MissionConfig = None):
    """
    Recalculates the trajectory using optimal parameters to generate
    detailed time series for plotting.

    If *cfg* is supplied, ``cfg.return_payload`` drives the return-leg base mass;
    otherwise the legacy behaviour (payload always returns) is preserved so the
    existing GUI keeps working while we migrate it.
    """
    if cfg is None:
        cfg = MissionConfig(
            use_magsail=use_magsail,
            mission_mode=mission_mode,
            max_fuel=constants.get("MAX_M_FUEL", MAX_M_FUEL),
        )

    plot_data = {'t': [], 'v': [], 'm': [], 'shield': [], 'x': []}
    if mission_mode == '2':
        plot_data.update({'t_return': [], 'v_return': [], 'm_return': [], 'shield_return': [], 'x_return': []})

    try:
        # --- Extract Constants ---
        ACCEL = constants['ACCEL']
        V_E = constants['V_E']
        M_BASE = constants['M_BASE']
        RHO_IMPACTORS = constants.get('RHO_IMPACTORS', 0.0)
        A_SHIELD = constants.get('A_SHIELD', 0.0)
        ETA_ABLATIVE = constants.get('ETA_ABLATIVE', np.inf)
        MIN_M_SHIELD_REMAINING = constants.get('MIN_M_SHIELD_REMAINING', 1.0)
        MIN_BRAKE_DECEL_EFFECTIVE = constants['MIN_BRAKE_DECEL_EFFECTIVE']
        V_F_BRAKING = constants['V_F_BRAKING']
        SECS_PER_YEAR = constants.get('SECS_PER_YEAR', 3600 * 24 * 365.25)
        C_LIGHT = constants.get('C_LIGHT', 2.998e8)
        RHO_ISM = constants.get('RHO_ISM', 0.0)
        B_COIL_MAX = constants.get('B_COIL_MAX', 0.0)
        LINEAR_DENSITY = constants.get('LINEAR_DENSITY', np.inf)
        MU_0 = constants.get('MU_0', 4 * np.pi * 1e-7)
        C_D_MAG = constants.get('C_D_MAG', 0.0)

        # --- FIX: Get ODE function correctly ---
        # Use a different local variable name to avoid UnboundLocalError
        # Default to the globally available 'ode_system_ablation' function
        local_ode_func = constants.get('ode_system_ablation', ode_system_ablation)
        if not callable(local_ode_func):
            print("ERROR: ODE function obtained is not callable!")
            # Attempt to fall back *definitely* to global scope if possible
            try:
                 local_ode_func = ode_system_ablation
                 if not callable(local_ode_func): raise NameError("Global ODE not callable")
                 print("WARN: Had to force fallback to global ode_system_ablation.")
            except NameError:
                 print("FATAL ERROR: Cannot find a callable ode_system_ablation function.")
                 return None
        # --- END FIX ---


        # --- Optimal Parameters ---
        m_fuel_total = optimal_params['fuel_total']
        m_magsail = optimal_params['magsail_mass'] if use_magsail else 0.0
        fuel_brake_fraction = optimal_params['brake_fraction']
        m_fuel_brake = m_fuel_total * fuel_brake_fraction
        m_fuel_accel = m_fuel_total - m_fuel_brake
        m_sail_mass = 0.0


        # --- OUTBOUND LEG ---
        outbound_res = sim_results.get('outbound')
        if not outbound_res:
            print("Error: Missing outbound leg results in sim_results.")
            return None

        # --- Get values calculated in the main report section ---
        t_accel = outbound_res.get('t_accel', np.nan)
        d_accel = outbound_res.get('d_accel', np.nan)
        v_max = outbound_res.get('v_max', np.nan)
        m_shield_initial = outbound_res.get('m_shield_initial', np.nan)
        loss_accel_main = outbound_res.get('loss_accel', 0.0)
        t_coast = outbound_res.get('t_coast', 0.0)
        d_coast = outbound_res.get('d_coast', 0.0)
        loss_coast_main = outbound_res.get('loss_coast', 0.0)
        v_start_brake = outbound_res.get('v_start_brake', np.nan)
        m_total_at_brake_start_main = outbound_res.get('m_total_at_brake_start')
        K_drag_mag_final_brake_main = outbound_res.get('K_drag_mag_final_brake')
        t_brake = outbound_res.get('t_brake', np.nan)

        if any(map(lambda x: not np.isfinite(x), [t_accel, d_accel, v_max, m_shield_initial, v_start_brake, t_brake])):
             print("ERROR (generate_plot_data): Essential input values from sim_results are missing or invalid.")
             return None

        # --- Recalculate shield masses INTERNALLY for plotting consistently ---
        # print("\nDEBUG: Recalculating shield states inside generate_plot_data (Corrected)") # Optional Debug
        shield_end_accel_plot = max(MIN_M_SHIELD_REMAINING, m_shield_initial - loss_accel_main)
        shield_start_brake_plot = max(MIN_M_SHIELD_REMAINING, shield_end_accel_plot - loss_coast_main)
        # print(f"  Initial Shield: {m_shield_initial:.4e}") # Optional Debug
        # print(f"  loss_accel_main: {loss_accel_main:.4e} -> End Accel Shield: {shield_end_accel_plot:.4e}") # Optional Debug
        # print(f"  loss_coast_main: {loss_coast_main:.4e} -> Start Brake Shield: {shield_start_brake_plot:.4e}") # Optional Debug

        # --- Verify K_drag if needed ---
        if K_drag_mag_final_brake_main is None:
            if use_magsail:
                A_eff_brake_start = calculate_magsail_area(m_magsail, v_start_brake, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0)
                K_drag_mag_final_brake_plot = 0.5 * C_D_MAG * A_eff_brake_start * RHO_ISM if np.isfinite(A_eff_brake_start) and A_eff_brake_start > 0 else 0.0
                K_drag_mag_final_brake_plot = K_drag_mag_final_brake_plot if np.isfinite(K_drag_mag_final_brake_plot) else 0.0
            else: K_drag_mag_final_brake_plot = 0.0
        else: K_drag_mag_final_brake_plot = K_drag_mag_final_brake_main

        # --- Verify total mass at brake start if needed ---
        if m_total_at_brake_start_main is None:
             extra_mass_return_fuel_plot = 0.0
             if mission_mode == '2': extra_mass_return_fuel_plot = m_fuel_total
             effective_m_base_outbound_plot = M_BASE + extra_mass_return_fuel_plot
             m_initial_total_outbound_plot_calc = effective_m_base_outbound_plot + m_shield_initial + m_sail_mass + m_magsail + m_fuel_total
             m_total_at_brake_start_plot = m_initial_total_outbound_plot_calc - m_fuel_accel - loss_accel_main - loss_coast_main
        else: m_total_at_brake_start_plot = m_total_at_brake_start_main

        # --- Effective base mass for outbound ODE ---
        extra_mass_return_fuel_ode = 0.0
        if mission_mode == '2': extra_mass_return_fuel_ode = m_fuel_total
        effective_m_base_outbound_ode = M_BASE + extra_mass_return_fuel_ode
        m_structure_final_ode_outbound = effective_m_base_outbound_ode + m_sail_mass + m_magsail

        # --- Calculate initial total mass (start of accel) ---
        m_initial_total_outbound = effective_m_base_outbound_ode + m_shield_initial + m_sail_mass + m_magsail + m_fuel_total


        # --- Generate Plot Data ---

        # 1. Acceleration Phase (Outbound)
        num_points_accel = 50
        t_accel_phase = np.linspace(0, t_accel, num_points_accel)
        v_accel_phase = ACCEL * t_accel_phase
        x_accel_phase = 0.5 * ACCEL * t_accel_phase**2
        m_end_accel = m_initial_total_outbound - m_fuel_accel - loss_accel_main
        m_total_accel_phase = np.linspace(m_initial_total_outbound, m_end_accel, num_points_accel)
        shield_accel_phase = np.linspace(m_shield_initial, shield_end_accel_plot, num_points_accel)
        shield_accel_phase = np.maximum(shield_accel_phase, MIN_M_SHIELD_REMAINING)

        plot_data['t'].extend(t_accel_phase.tolist())
        plot_data['v'].extend(v_accel_phase.tolist())
        plot_data['m'].extend(m_total_accel_phase.tolist())
        plot_data['shield'].extend(shield_accel_phase.tolist())
        plot_data['x'].extend(x_accel_phase.tolist())

        # 2. Coasting Phase (Outbound)
        t_start_coast = t_accel
        x_start_coast = d_accel
        m_start_coast = m_end_accel
        shield_start_coast_plot = shield_end_accel_plot

        num_points_coast = 50
        if t_coast > 1e-3:
            t_coast_phase_rel = np.linspace(0, t_coast, num_points_coast)
            t_coast_phase_abs = t_start_coast + t_coast_phase_rel
            v_coast_phase = np.linspace(v_max, v_start_brake, num_points_coast)
            x_coast_phase = x_start_coast + np.linspace(0, d_coast, num_points_coast)
            shield_coast_phase = np.linspace(shield_start_coast_plot, shield_start_brake_plot, num_points_coast)
            shield_coast_phase = np.maximum(shield_coast_phase, MIN_M_SHIELD_REMAINING)
            shield_mass_lost_during_coast = shield_start_coast_plot - shield_coast_phase
            m_total_coast_phase = m_start_coast - shield_mass_lost_during_coast

            plot_data['t'].extend(t_coast_phase_abs[1:].tolist())
            plot_data['v'].extend(v_coast_phase[1:].tolist())
            plot_data['m'].extend(m_total_coast_phase[1:].tolist())
            plot_data['shield'].extend(shield_coast_phase[1:].tolist())
            plot_data['x'].extend(x_coast_phase[1:].tolist())

        # 3. Braking Phase (Outbound) - RECALCULATE WITH SOLVE_IVP
        t_start_brake = t_start_coast + t_coast
        x_start_brake = x_start_coast + d_coast
        m_start_brake_plot = m_total_at_brake_start_plot
        shield_start_brake_ode = shield_start_brake_plot # Use the correctly calculated shield mass post-coast

        num_points_brake = 100
        if t_brake <= 1e-6 :
            print("WARN: Braking time (outbound) is near zero, skipping ODE recalculation for plot.")
            final_mass_from_sim = outbound_res.get('m_total_end')
            final_shield_from_sim = outbound_res.get('m_shield_end')
            if final_mass_from_sim is not None and final_shield_from_sim is not None:
                plot_data['t'].append(t_start_brake + t_brake)
                plot_data['v'].append(V_F_BRAKING)
                plot_data['m'].append(final_mass_from_sim)
                plot_data['shield'].append(max(final_shield_from_sim, MIN_M_SHIELD_REMAINING))
                plot_data['x'].append(x_start_brake + outbound_res.get('d_brake', 0))
        else:
            t_brake_eval = np.linspace(0, t_brake, num_points_brake)
            y0_brake = [v_start_brake, m_start_brake_plot, 0.0, shield_start_brake_ode]
            try:
                sol_brake_plot = solve_ivp(
                    fun=local_ode_func, # Use the resolved function
                    t_span=[0, t_brake * 1.01],
                    y0=y0_brake,
                    method="LSODA",
                    args=(
                        ACCEL, K_drag_mag_final_brake_plot, V_E,
                        m_structure_final_ode_outbound,
                        m_fuel_brake,
                        RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE,
                        None,              # ism_profile_fn
                    ),
                    t_eval=t_brake_eval,
                    rtol=1e-6, atol=1e-6
                )

                if sol_brake_plot.success:
                    t_brake_phase_abs = t_start_brake + sol_brake_plot.t
                    v_brake_phase = sol_brake_plot.y[0]
                    m_brake_phase = sol_brake_plot.y[1]
                    x_brake_phase = x_start_brake + sol_brake_plot.y[2]
                    shield_brake_phase = sol_brake_plot.y[3]
                    shield_brake_phase = np.maximum(shield_brake_phase, MIN_M_SHIELD_REMAINING)
                    v_brake_phase = np.maximum(v_brake_phase, 0.0)

                    plot_data['t'].extend(t_brake_phase_abs[1:].tolist())
                    plot_data['v'].extend(v_brake_phase[1:].tolist())
                    plot_data['m'].extend(m_brake_phase[1:].tolist())
                    plot_data['shield'].extend(shield_brake_phase[1:].tolist())
                    plot_data['x'].extend(x_brake_phase[1:].tolist())
                else:
                    print(f"WARN: solve_ivp for plot (outbound braking) failed: {sol_brake_plot.message}")
                    # Add final point manually if possible
                    final_mass_from_sim = outbound_res.get('m_total_end')
                    final_shield_from_sim = outbound_res.get('m_shield_end')
                    if final_mass_from_sim is not None and final_shield_from_sim is not None:
                         plot_data['t'].append(t_start_brake + t_brake)
                         plot_data['v'].append(V_F_BRAKING)
                         plot_data['m'].append(final_mass_from_sim)
                         plot_data['shield'].append(max(final_shield_from_sim, MIN_M_SHIELD_REMAINING))
                         plot_data['x'].append(x_start_brake + outbound_res.get('d_brake', 0))

            except Exception as e_brake_plot:
                print(f"Error recalculating braking ODE (outbound) for plot: {e_brake_plot}")
                traceback.print_exc()
                return None

        # --- RETURN LEG - IF APPLICABLE ---
        if mission_mode == '2' and sim_results.get('return_success'):
             print("Generating data for return leg...")
             return_res = sim_results.get('return')
             if not return_res:
                 print("Error: Missing return leg results in sim_results.")
             else:
                 # --- Extract Return Results ---
                 t_accel_ret = return_res.get('t_accel', np.nan)
                 d_accel_ret = return_res.get('d_accel', np.nan)
                 v_max_ret = return_res.get('v_max', np.nan)
                 m_shield_initial_ret = return_res.get('m_shield_initial', np.nan) # Shield at start of return
                 loss_accel_main_ret = return_res.get('loss_accel', 0.0)
                 t_coast_ret = return_res.get('t_coast', 0.0)
                 d_coast_ret = return_res.get('d_coast', 0.0)
                 loss_coast_main_ret = return_res.get('loss_coast', 0.0)
                 v_start_brake_ret = return_res.get('v_start_brake', np.nan)
                 m_total_at_brake_start_main_ret = return_res.get('m_total_at_brake_start')
                 K_drag_mag_final_brake_main_ret = return_res.get('K_drag_mag_final_brake')
                 t_brake_ret = return_res.get('t_brake', np.nan)

                 if any(map(lambda x: not np.isfinite(x), [t_accel_ret, d_accel_ret, v_max_ret, m_shield_initial_ret, v_start_brake_ret, t_brake_ret])):
                     print("ERROR (generate_plot_data - Return): Essential input values from return_res are missing or invalid.")
                     # Skip return plot generation
                 else:
                     # Assume same fuel allocation
                     m_fuel_return_total = m_fuel_total
                     m_fuel_return_accel = m_fuel_accel
                     m_fuel_return_brake = m_fuel_brake

                     # --- FIX: Recalculate shield masses INTERNALLY for return plot ---
                     # print("\nDEBUG: Recalculating shield states inside generate_plot_data (Return)")
                     shield_end_accel_plot_ret = max(MIN_M_SHIELD_REMAINING, m_shield_initial_ret - loss_accel_main_ret)
                     shield_start_brake_plot_ret = max(MIN_M_SHIELD_REMAINING, shield_end_accel_plot_ret - loss_coast_main_ret)
                     # print(f"  Initial Return Shield: {m_shield_initial_ret:.4e}")
                     # print(f"  loss_accel_main_ret: {loss_accel_main_ret:.4e} -> End Accel Shield Return: {shield_end_accel_plot_ret:.4e}")
                     # print(f"  loss_coast_main_ret: {loss_coast_main_ret:.4e} -> Start Brake Shield Return: {shield_start_brake_plot_ret:.4e}")
                     # --- END FIX ---

                     # --- Verify K_drag for return plot ---
                     if K_drag_mag_final_brake_main_ret is None:
                         if use_magsail:
                             A_eff_brake_start_ret = calculate_magsail_area(m_magsail, v_start_brake_ret, RHO_ISM, B_COIL_MAX, LINEAR_DENSITY, MU_0)
                             K_drag_mag_final_brake_plot_ret = 0.5 * C_D_MAG * A_eff_brake_start_ret * RHO_ISM if np.isfinite(A_eff_brake_start_ret) and A_eff_brake_start_ret > 0 else 0.0
                             K_drag_mag_final_brake_plot_ret = K_drag_mag_final_brake_plot_ret if np.isfinite(K_drag_mag_final_brake_plot_ret) else 0.0
                         else: K_drag_mag_final_brake_plot_ret = 0.0
                     else: K_drag_mag_final_brake_plot_ret = K_drag_mag_final_brake_main_ret

                     # --- Verify total mass at brake start for return plot ---
                     if m_total_at_brake_start_main_ret is None:
                         m_base_return_plot = M_BASE
                         m_initial_total_return_plot_calc = m_base_return_plot + m_shield_initial_ret + m_sail_mass + m_magsail + m_fuel_return_total
                         m_total_at_brake_start_plot_ret = m_initial_total_return_plot_calc - m_fuel_return_accel - loss_accel_main_ret - loss_coast_main_ret
                     else: m_total_at_brake_start_plot_ret = m_total_at_brake_start_main_ret

                     # Base mass for return leg ODE — honour the user's choice
                     m_base_return_ode = M_BASE if cfg.return_payload else M_STRUCTURE
                     m_structure_final_ode_return = m_base_return_ode + m_sail_mass + m_magsail

                     # Initial total mass for return leg (start of accel)
                     m_initial_total_return = m_base_return_ode + m_shield_initial_ret + m_sail_mass + m_magsail + m_fuel_return_total

                     # --- Plotting Offsets ---
                     t_offset_return = plot_data['t'][-1] if plot_data['t'] else 0
                     x_offset_return = 0 # Reset distance for return plot

                     # 1. Acceleration Phase (Return)
                     num_points_accel_ret = 50
                     t_accel_phase_ret_abs = t_offset_return + np.linspace(0, t_accel_ret, num_points_accel_ret)
                     v_accel_phase_ret = ACCEL * np.linspace(0, t_accel_ret, num_points_accel_ret)
                     x_accel_phase_ret_abs = x_offset_return + 0.5 * ACCEL * np.linspace(0, t_accel_ret, num_points_accel_ret)**2
                     m_end_accel_ret = m_initial_total_return - m_fuel_return_accel - loss_accel_main_ret
                     m_total_accel_phase_ret = np.linspace(m_initial_total_return, m_end_accel_ret, num_points_accel_ret)
                     shield_accel_phase_ret = np.linspace(m_shield_initial_ret, shield_end_accel_plot_ret, num_points_accel_ret)
                     shield_accel_phase_ret = np.maximum(shield_accel_phase_ret, MIN_M_SHIELD_REMAINING)

                     plot_data['t_return'].extend(t_accel_phase_ret_abs.tolist())
                     plot_data['v_return'].extend(v_accel_phase_ret.tolist())
                     plot_data['m_return'].extend(m_total_accel_phase_ret.tolist())
                     plot_data['shield_return'].extend(shield_accel_phase_ret.tolist())
                     plot_data['x_return'].extend(x_accel_phase_ret_abs.tolist())

                     # 2. Coasting Phase (Return)
                     t_start_coast_ret_abs = t_offset_return + t_accel_ret
                     x_start_coast_ret_abs = x_offset_return + d_accel_ret
                     m_start_coast_ret = m_end_accel_ret
                     shield_start_coast_plot_ret = shield_end_accel_plot_ret # Use internal value

                     num_points_coast_ret = 50
                     if t_coast_ret > 1e-3:
                         t_coast_phase_rel_ret = np.linspace(0, t_coast_ret, num_points_coast_ret)
                         t_coast_phase_abs_ret = t_start_coast_ret_abs + t_coast_phase_rel_ret
                         v_coast_phase_ret = np.linspace(v_max_ret, v_start_brake_ret, num_points_coast_ret)
                         x_coast_phase_ret_abs = x_start_coast_ret_abs + np.linspace(0, d_coast_ret, num_points_coast_ret)
                         # Use internal shield values for linspace
                         shield_coast_phase_ret = np.linspace(shield_start_coast_plot_ret, shield_start_brake_plot_ret, num_points_coast_ret)
                         shield_coast_phase_ret = np.maximum(shield_coast_phase_ret, MIN_M_SHIELD_REMAINING)
                         shield_mass_lost_during_coast_ret = shield_start_coast_plot_ret - shield_coast_phase_ret
                         m_total_coast_phase_ret = m_start_coast_ret - shield_mass_lost_during_coast_ret

                         plot_data['t_return'].extend(t_coast_phase_abs_ret[1:].tolist())
                         plot_data['v_return'].extend(v_coast_phase_ret[1:].tolist())
                         plot_data['m_return'].extend(m_total_coast_phase_ret[1:].tolist())
                         plot_data['shield_return'].extend(shield_coast_phase_ret[1:].tolist())
                         plot_data['x_return'].extend(x_coast_phase_ret_abs[1:].tolist())

                     # 3. Braking Phase (Return) - RECALCULATE WITH SOLVE_IVP
                     t_start_brake_ret_abs = t_start_coast_ret_abs + t_coast_ret
                     x_start_brake_ret_abs = x_start_coast_ret_abs + d_coast_ret
                     m_start_brake_plot_ret = m_total_at_brake_start_plot_ret # Use potentially reconstructed mass
                     shield_start_brake_ode_ret = shield_start_brake_plot_ret # Use internal shield value

                     num_points_brake_ret = 100
                     if t_brake_ret <= 1e-6:
                         # ... (handle zero brake time) ...
                          final_mass_from_sim_ret = return_res.get('m_final_after_return')
                          final_shield_from_sim_ret = return_res.get('m_shield_final_after_return')
                          if final_mass_from_sim_ret is not None and final_shield_from_sim_ret is not None:
                               plot_data['t_return'].append(t_start_brake_ret_abs + t_brake_ret)
                               plot_data['v_return'].append(V_F_BRAKING)
                               plot_data['m_return'].append(final_mass_from_sim_ret)
                               plot_data['shield_return'].append(max(final_shield_from_sim_ret, MIN_M_SHIELD_REMAINING))
                               plot_data['x_return'].append(x_start_brake_ret_abs + return_res.get('d_brake', 0))
                     else:
                         t_brake_eval_ret = np.linspace(0, t_brake_ret, num_points_brake_ret)
                         y0_brake_ret = [v_start_brake_ret, m_start_brake_plot_ret, 0.0, shield_start_brake_ode_ret] # Use internal shield value
                         try:
                             sol_brake_plot_ret = solve_ivp(
                                 fun=local_ode_func, # Use resolved function
                                 t_span=[0, t_brake_ret * 1.01],
                                 y0=y0_brake_ret,
                                 method="LSODA",
                                 args=(
                                     ACCEL, K_drag_mag_final_brake_plot_ret, V_E,
                                     m_structure_final_ode_return,
                                     m_fuel_return_brake,
                                     RHO_IMPACTORS, A_SHIELD, ETA_ABLATIVE,
                                     None,              # ism_profile_fn
                                 ),
                                 t_eval=t_brake_eval_ret,
                                 rtol=1e-8, atol=1e-8
                             )

                             if sol_brake_plot_ret.success:
                                 t_brake_phase_abs_ret = t_start_brake_ret_abs + sol_brake_plot_ret.t
                                 v_brake_phase_ret = sol_brake_plot_ret.y[0]
                                 m_brake_phase_ret = sol_brake_plot_ret.y[1]
                                 x_brake_phase_ret_abs = x_start_brake_ret_abs + sol_brake_plot_ret.y[2]
                                 shield_brake_phase_ret = sol_brake_plot_ret.y[3]
                                 shield_brake_phase_ret = np.maximum(shield_brake_phase_ret, MIN_M_SHIELD_REMAINING)
                                 v_brake_phase_ret = np.maximum(v_brake_phase_ret, 0.0)

                                 plot_data['t_return'].extend(t_brake_phase_abs_ret[1:].tolist())
                                 plot_data['v_return'].extend(v_brake_phase_ret[1:].tolist())
                                 plot_data['m_return'].extend(m_brake_phase_ret[1:].tolist())
                                 plot_data['shield_return'].extend(shield_brake_phase_ret[1:].tolist())
                                 plot_data['x_return'].extend(x_brake_phase_ret_abs[1:].tolist())
                             else:
                                 print(f"WARN: solve_ivp for plot (return braking) failed: {sol_brake_plot_ret.message}")
                                 # ... (add final point manually if needed) ...
                                 final_mass_from_sim_ret = return_res.get('m_final_after_return')
                                 final_shield_from_sim_ret = return_res.get('m_shield_final_after_return')
                                 if final_mass_from_sim_ret is not None and final_shield_from_sim_ret is not None:
                                      plot_data['t_return'].append(t_start_brake_ret_abs + t_brake_ret)
                                      plot_data['v_return'].append(V_F_BRAKING)
                                      plot_data['m_return'].append(final_mass_from_sim_ret)
                                      plot_data['shield_return'].append(max(final_shield_from_sim_ret, MIN_M_SHIELD_REMAINING))
                                      plot_data['x_return'].append(x_start_brake_ret_abs + return_res.get('d_brake', 0))

                         except Exception as e_brake_plot_ret:
                             print(f"Error recalculating return braking ODE for plot: {e_brake_plot_ret}")
                             traceback.print_exc()


        # Convert lists to numpy arrays for easier future operations
        for key in plot_data:
            if isinstance(plot_data[key], list): # Ensure it's a list before converting
                 plot_data[key] = np.array(plot_data[key])

        print("Finished generating plot data.")
        return plot_data

    except KeyError as ke:
        print(f"Error generating plot data: Missing key in constants or sim_results - {ke}")
        traceback.print_exc()
        return None
    except Exception as e:
        print(f"Error generating data for plots: {type(e).__name__} - {e}")
        traceback.print_exc()
        return None
    
# ==============================================================================
# --- NEW FUNCTION TO CREATE THE PLOTS ---
# ==============================================================================
def create_plots(plot_data, constants, mission_mode):
    """Creates and displays the simulation plots."""
    if plot_data is None:
        print("No data generated for plotting.")
        return

    SECS_PER_YEAR = constants.get('SECS_PER_YEAR', 3600 * 24 * 365.25)
    C_LIGHT = constants.get('C_LIGHT', 2.998e8)
    D_TRAPPIST = constants.get('D_TRAPPIST', 3.749e17)
    MIN_M_SHIELD_REMAINING = constants.get('MIN_M_SHIELD_REMAINING', 1.0)

    # --- Conversions for more readable units ---
    t_years = plot_data['t'] / SECS_PER_YEAR
    velocity_c = plot_data['v'] / C_LIGHT * 100 # Velocity in %c
    mass_ktonnes = plot_data['m'] / 1e6 # Mass in kilotonnes
    shield_mass_ktonnes = plot_data['shield'] / 1e6 # Shield mass in kilotonnes
    distance_ly = plot_data['x'] / (C_LIGHT * SECS_PER_YEAR) # Distance in light-years

    target_dist_ly = D_TRAPPIST / (C_LIGHT * SECS_PER_YEAR)
    min_shield_ktonnes = MIN_M_SHIELD_REMAINING / 1e6

    # --- Create Figure and Axes ---
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True) # Share X axis (time)
    mode_desc = "One-Way" if mission_mode == '1' else "Round Trip"
    fig.suptitle(f'Interstellar Flight Simulation to TRAPPIST-1 (Mode: {mode_desc})', fontsize=16)

    # --- Plot 1: Velocity vs Time ---
    axs[0, 0].plot(t_years, velocity_c, label='Outbound', color='blue')
    axs[0, 0].set_ylabel('Velocity (% of c)')
    axs[0, 0].set_title('Velocity vs Time')
    axs[0, 0].grid(True, linestyle=':')

    # --- Plot 2: Total Mass vs Time ---
    axs[0, 1].plot(t_years, mass_ktonnes, label='Outbound', color='red')
    axs[0, 1].set_ylabel('Total Mass (kTonnes)')
    axs[0, 1].set_title('Total Mass vs Time')
    axs[0, 1].grid(True, linestyle=':')

    # --- Plot 3: Shield Mass vs Time ---
    axs[1, 0].plot(t_years, shield_mass_ktonnes, label='Outbound', color='green')
    axs[1, 0].axhline(min_shield_ktonnes, color='grey', linestyle='--', linewidth=1, label=f'Min ({min_shield_ktonnes:.2e} kT)')
    axs[1, 0].set_xlabel('Time (years)')
    axs[1, 0].set_ylabel('Shield Mass (kTonnes)')
    axs[1, 0].set_title('Shield Mass vs Time')
    axs[1, 0].grid(True, linestyle=':')
    axs[1, 0].set_ylim(bottom=0) # Ensure Y axis starts at 0

    # --- Plot 4: Distance vs Time ---
    axs[1, 1].plot(t_years, distance_ly, label='Outbound', color='purple')
    axs[1, 1].axhline(target_dist_ly, color='grey', linestyle='--', linewidth=1, label=f'TRAPPIST-1 ({target_dist_ly:.1f} ly)')
    axs[1, 1].set_xlabel('Time (years)')
    axs[1, 1].set_ylabel('Distance Traveled (light-years)')
    axs[1, 1].set_title('Distance vs Time')
    axs[1, 1].grid(True, linestyle=':')

    # --- Add Return Data if it exists ---
    if mission_mode == '2' and 't_return' in plot_data and len(plot_data['t_return']) > 0:
        t_years_ret = plot_data['t_return'] / SECS_PER_YEAR
        velocity_c_ret = plot_data['v_return'] / C_LIGHT * 100
        mass_ktonnes_ret = plot_data['m_return'] / 1e6
        shield_mass_ktonnes_ret = plot_data['shield_return'] / 1e6
        # Return distance: starts at 0 and goes towards the target (Earth)
        distance_ly_ret = plot_data['x_return'] / (C_LIGHT * SECS_PER_YEAR)

        axs[0, 0].plot(t_years_ret, velocity_c_ret, label='Return', color='cyan', linestyle='--')
        axs[0, 1].plot(t_years_ret, mass_ktonnes_ret, label='Return', color='orange', linestyle='--')
        axs[1, 0].plot(t_years_ret, shield_mass_ktonnes_ret, label='Return', color='lime', linestyle='--')
        axs[1, 1].plot(t_years_ret, distance_ly_ret, label='Return', color='magenta', linestyle='--') # Plots return distance starting from 0

    # --- Add Legends ---
    for ax_row in axs:
        for ax in ax_row:
            ax.legend()

    # --- Adjust Layout and Show ---
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust for main title
    plt.savefig("interstellar_simulation_plot.png")

# ==============================================================================
# --- Main Execution Block (COMPLETO - SIN MODO 3 RENDEZVOUS) ---
# ==============================================================================
if __name__ == "__main__":

    # --- User Configuration ---
    def ask_yes_no(question, default=True):
        """Helper function to ask y/n questions."""
        suffix = " (Y/n)" if default else " (y/n)"
        while True:
            answer = input(f"{question}{suffix}: ").strip().lower()
            if answer == "":
                return default
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            print("Please answer 'y' or 'n'.")

    print("--- Interstellar Mission Configuration ---")
    print("\nSelect Mission Type:")
    print("  1: One-Way Trip to TRAPPIST-1")
    print("  2: Round Trip (Return to Earth after reaching TRAPPIST-1)")
    mission_choice_input = input("Enter choice (1 or 2) [1]: ").strip()
    if mission_choice_input in ("1", "2"):
        mission_mode = mission_choice_input
    else:
        if mission_choice_input != "":
            print("Invalid selection. Defaulting to One-Way Trip (1).")
        mission_mode = "1"

    IS_ONE_WAY = mission_mode == "1"
    IS_ROUND_TRIP_STANDARD = mission_mode == "2"
    INCLUDE_RETURN_TRIP = IS_ROUND_TRIP_STANDARD

    print(
        f"Selected Mission Mode: {mission_mode} - {'One-Way' if IS_ONE_WAY else 'Round Trip Standard'}"
    )

    use_magsail = ask_yes_no(
        "Use Magnetic Sail for braking assistance (all applicable legs)?", default=True
    )
    print(f"  Magsail {'WILL' if use_magsail else 'will NOT'} be included.")

    if use_magsail:
        MIN_BRAKE_DECEL_EFFECTIVE = 0.001 * 9.81
        print(
            f"\nNOTE: Using Magsail. Relaxed Min Braking Decel Requirement to {MIN_BRAKE_DECEL_EFFECTIVE:.4f} m/s^2 ({MIN_BRAKE_DECEL_EFFECTIVE/9.81:.4f} g)"
        )
    else:
        MIN_BRAKE_DECEL_EFFECTIVE = ACCEL
        print(
            f"\nNOTE: Not using Magsail. Min Braking Decel Requirement is {MIN_BRAKE_DECEL_EFFECTIVE:.4f} m/s^2 ({MIN_BRAKE_DECEL_EFFECTIVE/9.81:.3f} g)"
        )

    # --- Max fuel per leg ---
    max_fuel = MAX_M_FUEL  # default from module constant
    MAX_M_FUEL_INPUT = input(
        f"Max fuel per leg (kilotonnes)? (default: {MAX_M_FUEL/1e6:.0f}): "
    )
    try:
        if MAX_M_FUEL_INPUT.strip() != "":
            new_limit = float(MAX_M_FUEL_INPUT) * 1e6
            if new_limit >= 1e5:
                max_fuel = new_limit
            else:
                print("  Input limit too low. Using default.")
        print(f"  Max fuel per leg set to {max_fuel:.2e} kg ({max_fuel/1e6:.0f} kTonnes)")
    except ValueError:
        print(f"  Invalid input. Using default max fuel ({max_fuel/1e6:.0f} kTonnes).")

    # --- Return payload choice (only relevant for round trip) ---
    return_payload = True
    if IS_ROUND_TRIP_STANDARD:
        return_payload = ask_yes_no(
            "Does the payload return to Earth (vs. only structure)?", default=True
        )
        print(f"  Return payload: {'YES' if return_payload else 'NO (structure only)'}")

    # --- Shield safety factor ---
    shield_factor = 1.5
    SHIELD_SAFETY_FACTOR_TEMP = input(
        f"Enter Shield Safety Factor (e.g., 1.5 for 50% extra, default=1.5): "
    )
    if SHIELD_SAFETY_FACTOR_TEMP.strip():
        try:
            input_factor = float(SHIELD_SAFETY_FACTOR_TEMP)
            if input_factor >= 1.0:
                shield_factor = input_factor
                print(f"Using user-provided safety factor: {shield_factor:.2f}")
            else:
                print(f"Invalid input: must be >= 1.0. Using default 1.5.")
        except ValueError:
            print(f"Invalid input: not a number. Using default 1.5.")
    else:
        print(f"No input provided. Using default safety factor: 1.5.")

    # --- Build the immutable MissionConfig ---
    cfg = MissionConfig(
        use_magsail=use_magsail,
        mission_mode=mission_mode,
        shield_factor=shield_factor,
        max_fuel=max_fuel,
        return_payload=return_payload,
        min_brake_decel=MIN_BRAKE_DECEL_EFFECTIVE,
    )

    # Keep module-level SHIELD_SAFETY_FACTOR in sync for any legacy code paths
    # that still read it (e.g. the report section below).
    SHIELD_SAFETY_FACTOR = shield_factor

    start_time_main_clock = time.time()

    print("\n--- Simulation Configuration ---")
    print(f"  Payload Mass (M_PAYLOAD):     {M_PAYLOAD:.1e} kg")
    print(f"  Structure Mass (M_STRUCTURE): {M_STRUCTURE:.1e} kg")
    print(f"  Base Mass (M_BASE = Pay+Struct): {M_BASE:.1e} kg")
    print(f"  Propulsive Accel/Decel: {ACCEL:.4f} m/s^2 ({ACCEL/9.81:.3f} g)")
    print(
        f"  Min Braking Decel Req.: {MIN_BRAKE_DECEL_EFFECTIVE:.4f} m/s^2 ({MIN_BRAKE_DECEL_EFFECTIVE/9.81:.4f} g)"
    )
    print(f"  Exhaust Velocity (V_E): {V_E:.1e} m/s")
    print(f"  ISM Density (RHO_ISM):  {RHO_ISM:.2e} kg/m^3 (For Drag)")
    print(
        f"  Impactor Density (RHO_IMPACTORS): {RHO_IMPACTORS:.2e} kg/m^3 (For Shield Ablation)"
    )
    print(f"  Shield Area (A_SHIELD): {A_SHIELD:.1f} m^2")
    print(
        f"  Ablation Energy (ETA_ABLATIVE): {ETA_ABLATIVE:.2e} J/kg (PICA Q* Estimate)"
    )
    print(f"  Shield Safety Factor:         {shield_factor:.2f}")
    print(
        f"  Max Initial Shield Mass:{MAX_M_SHIELD:.1e} kg ({MAX_M_SHIELD/1e3:.0f} kTonnes)"
    )
    print(f"  Min Remaining Shield:         {MIN_M_SHIELD_REMAINING:.1f} kg")
    if use_magsail:
        print(f"  Max Coil Field (B_COIL):{B_COIL_MAX:.1f} T")
        print(f"  Coil Linear Density:      {LINEAR_DENSITY:.2f} kg/m")
        print(
            f"  Max Coil Radius:          {R_COIL_MAX_PHYSICAL:.1e} m ({R_COIL_MAX_PHYSICAL/1e3:.0f} km)"
        )
        print(f"  Max Magsail Mass (Optim): {MAX_M_MAGSAIL_OPTIMIZATION:.1e} kg")
    print(f"  Target Final Velocity:  {V_F_BRAKING:.1f} m/s")
    print(
        f"  Max Fuel Mass (Optim Bound): {max_fuel:.1e} kg (Note: Applies to outbound leg fuel burn)\n"
    )

    bounds_optim = cfg.with_bounds_for(use_magsail)
    num_optim_params = 3 if use_magsail else 2
    bound_str = (
        f"Fuel=[{bounds_optim[0][0]:.1e}, {bounds_optim[0][1]:.1e}], "
        f"Magsail=[{bounds_optim[1][0]:.1e}, {bounds_optim[1][1]:.1e}], "
        f"BrakeFrac=[{bounds_optim[2][0]:.1f}, {bounds_optim[2][1]:.2f}]"
        if use_magsail else
        f"Fuel=[{bounds_optim[0][0]:.1e}, {bounds_optim[0][1]:.1e}], "
        f"BrakeFrac=[{bounds_optim[1][0]:.1f}, {bounds_optim[1][1]:.2f}]"
    )
    print(f"Optimization Bounds ({'Magsail Enabled' if use_magsail else 'Magsail Disabled'}): {bound_str}")
    print("-" * 30)

    print(
        f"Starting global optimization (Differential Evolution) for OUTBOUND leg ({num_optim_params} parameters)..."
    )
    if mission_mode == "2":
        print(
            "  (Objective function includes return fuel mass penalty AND estimates round-trip shield need)"
        )
    print(f"Using popsize={POPSIZE}, maxiter={MAXITER}, workers={WORKERS}")
    start_time_optim = time.time()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        result_optim = differential_evolution(
            func=calculate_total_time,
            bounds=bounds_optim,
            args=(cfg,),
            strategy=STRATEGY,
            maxiter=MAXITER,
            popsize=POPSIZE,
            tol=TOL_DE,
            mutation=MUTATION,
            recombination=RECOMBINATION,
            disp=True,
            updating="deferred",
            workers=WORKERS,
        )
    end_time_optim = time.time()
    print(
        f"\nOptimization finished in {end_time_optim - start_time_optim:.2f} seconds."
    )

    # --- Process and Report Results ---
    if (
        result_optim.success
        and np.isfinite(result_optim.fun)
        and result_optim.fun < np.inf / 1.1
    ):
        optimal_params_raw = result_optim.x
        min_time_objective_val = result_optim.fun

        if use_magsail:
            if len(optimal_params_raw) != 3:
                print("ERROR: Optimizer parameter mismatch (Magsail)")
                sys.exit(1)
            optimal_m_fuel_total = np.clip(
                optimal_params_raw[0], bounds_optim[0][0], bounds_optim[0][1]
            )
            optimal_m_magsail = np.clip(
                optimal_params_raw[1], bounds_optim[1][0], bounds_optim[1][1]
            )
            optimal_fuel_brake_fraction = np.clip(
                optimal_params_raw[2], bounds_optim[2][0], bounds_optim[2][1]
            )
        else:
            if len(optimal_params_raw) != 2:
                print("ERROR: Optimizer parameter mismatch (No Magsail)")
                sys.exit(1)
            optimal_m_fuel_total = np.clip(
                optimal_params_raw[0], bounds_optim[0][0], bounds_optim[0][1]
            )
            optimal_m_magsail = 0.0
            optimal_fuel_brake_fraction = np.clip(
                optimal_params_raw[1], bounds_optim[1][0], bounds_optim[1][1]
            )

        effective_m_magsail_report = (
            optimal_m_magsail if use_magsail else 0.0
        )
        report_note = "" if use_magsail else " (User Choice: No Magsail)"

        print(
            "\nRecalculating final OUTBOUND trajectory details with optimal parameters..."
        )
        if report_note:
            print(f"NOTE: {report_note}")
        if mission_mode == "2":  # Only apply for Mode 2
            print(
                f"NOTE: Recalculation uses effective base mass including return fuel (approx {optimal_m_fuel_total:.3e} kg)."
            )
            print(
                f"NOTE: Initial shield calculation includes estimated return leg energy deposition."
            )

        # (Initialize variables for outbound report)
        report_t_total_outbound_sec = np.nan
        report_m_shield_initial = np.nan
        report_v_max = np.nan
        report_t_accel = np.nan
        report_d_accel = np.nan
        report_loss_accel = np.nan
        m_coasting_mass_start_report = np.nan
        report_a_eff_at_vmax = np.nan
        report_r_eff_at_vmax = np.nan
        report_K_coast = np.nan
        v_start_final_brake_report = np.nan
        report_t_coast = np.nan
        report_d_coast = np.nan
        report_loss_coast = np.nan
        report_m_shield_at_brake_start = np.nan
        report_m_total_at_brake_start = np.nan
        report_a_eff_at_brake_start = np.nan
        report_r_eff_at_brake_start = np.nan
        report_K_drag_mag_final_brake = np.nan
        report_t_final_brake = np.nan
        report_d_final_brake = np.nan
        report_fuel_used_brake = np.nan
        report_loss_brake = np.nan
        report_m_total_end_journey = np.nan
        report_m_shield_end_journey = np.nan
        report_r_coil = np.nan
        report_a_coil = np.nan
        report_E_total_rec_est = np.nan
        valid_outbound_report = False
        warning_message_outbound = ""
        outbound_calculation_cache = {}  # Reset cache

        try:  # Start of outbound recalculation try-block
            # --- Step 0 report: Calculate effective base mass for report ---
            extra_mass_return_fuel_report = 0.0
            if mission_mode == "2":  # Only for Mode 2
                extra_mass_return_fuel_report = optimal_m_fuel_total
            effective_m_base_report = M_BASE + extra_mass_return_fuel_report
            print(
                f"  Using effective base mass for report: {effective_m_base_report:.3e} kg (M_BASE={M_BASE:.3e} + ReturnFuel={extra_mass_return_fuel_report:.3e})"
            )

            # --- Step 1 report: Estimate Energy (Outbound + Return approx if Mode 2), Calc Initial Shield Mass ---
            optimal_m_sail_mass = 0.0
            optimal_m_fuel_brake = optimal_m_fuel_total * optimal_fuel_brake_fraction
            optimal_m_fuel_accel = optimal_m_fuel_total - optimal_m_fuel_brake
            if optimal_m_fuel_accel <= 1e-3:
                raise ValueError("Insuff accel fuel for report.")
            # --- 1a. Estimate Outbound Energy (Report) ---
            E_total_received_est_outbound = 0.0
            v_max_est_rep_out = solve_v_max(
                optimal_m_fuel_accel,
                optimal_m_sail_mass,
                effective_m_magsail_report,
                effective_m_base_report,
                0.0,
                V_E,
            )
            if np.isnan(v_max_est_rep_out) or v_max_est_rep_out <= V_F_BRAKING:
                raise ValueError("Invalid v_max est out for report.")
            d_accel_est_out = 0.0
            d_coast_est_out = 0.0
            d_brake_est_out = 0.0
            try:  # (Estimate outbound distances and energy - full logic)
                if ACCEL <= 1e-9:
                    raise ValueError("Zero Accel")
                t_accel_est_out = v_max_est_rep_out / ACCEL
                d_accel_est_out = 0.5 * ACCEL * t_accel_est_out**2
                v_start_brake_est_out = max(0.8 * v_max_est_rep_out, V_F_BRAKING + 1.0)
                A_sail_mag_brake_est_out = calculate_magsail_area(
                    effective_m_magsail_report,
                    v_start_brake_est_out,
                    RHO_ISM,
                    B_COIL_MAX,
                    LINEAR_DENSITY,
                    MU_0,
                )
                K_drag_brake_est_out = (
                    0.5 * C_D_MAG * A_sail_mag_brake_est_out * RHO_ISM
                    if np.isfinite(A_sail_mag_brake_est_out)
                    and A_sail_mag_brake_est_out > 0
                    else 0.0
                )
                K_drag_brake_est_out = (
                    K_drag_brake_est_out if np.isfinite(K_drag_brake_est_out) else 0.0
                )
                mass_est_brake_out = (
                    effective_m_base_report + effective_m_magsail_report + 1e6
                )
                v_avg_brake_est_sq_out = (
                    (v_start_brake_est_out + V_F_BRAKING) / 2.0
                ) ** 2
                avg_accel_brake_est_out = ACCEL + (
                    K_drag_brake_est_out * v_avg_brake_est_sq_out
                ) / (mass_est_brake_out + 1e-9)
                avg_accel_brake_est_out = max(1e-9, avg_accel_brake_est_out)
                t_brake_est_crude_out = (
                    v_start_brake_est_out - V_F_BRAKING
                ) / avg_accel_brake_est_out
                d_brake_est_crude_out = (
                    (v_start_brake_est_out + V_F_BRAKING) / 2.0 * t_brake_est_crude_out
                    if np.isfinite(t_brake_est_crude_out)
                    else D_TRAPPIST
                )
                d_brake_est_out = max(
                    0.0,
                    d_brake_est_crude_out
                    if np.isfinite(d_brake_est_crude_out)
                    else D_TRAPPIST,
                )
                d_brake_est_out = min(
                    d_brake_est_out,
                    D_TRAPPIST - d_accel_est_out
                    if np.isfinite(d_accel_est_out)
                    else D_TRAPPIST,
                )
                d_brake_est_out = max(0.0, d_brake_est_out)
                d_coast_est_out = max(
                    0.0, D_TRAPPIST - d_accel_est_out - d_brake_est_out
                )
                if d_accel_est_out > 0 and v_max_est_rep_out > 0:
                    E_part = (
                        (
                            0.125
                            * RHO_IMPACTORS
                            * A_SHIELD
                            / ACCEL
                            * v_max_est_rep_out**4
                        )
                        if (ACCEL > 1e-9 and RHO_IMPACTORS > 0 and A_SHIELD > 0)
                        else 0
                    )
                    E_total_received_est_outbound += (
                        E_part if np.isfinite(E_part) else 0
                    )
                if d_coast_est_out > 0:
                    E_part = (
                        (
                            0.5
                            * RHO_IMPACTORS
                            * A_SHIELD
                            * v_max_est_rep_out**2
                            * d_coast_est_out
                        )
                        if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                        else 0
                    )
                    E_total_received_est_outbound += (
                        E_part if np.isfinite(E_part) else 0
                    )
                if d_brake_est_out > 0:
                    E_part = (
                        (
                            0.5
                            * RHO_IMPACTORS
                            * A_SHIELD
                            * ((v_start_brake_est_out**2 + V_F_BRAKING**2) / 2.0)
                            * d_brake_est_out
                        )
                        if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                        else 0
                    )
                    E_total_received_est_outbound += (
                        E_part if np.isfinite(E_part) else 0
                    )
                E_total_received_est_outbound = max(0.0, E_total_received_est_outbound)
            except Exception as e_est_out_rep:
                print(
                    f"  WARN: Outbound energy estimation failed for report: {e_est_out_rep}"
                )
                E_total_received_est_outbound = 0.0

            # --- 1b. Estimate Return Energy (Report, only if Mode 2) ---
            E_total_received_est_return = 0.0
            if mission_mode == "2":  # Only for Mode 2
                try:
                    m_base_return_est = M_BASE  # Mode 2 returns with payload
                    m_shield_req_ideal_outbound = (
                        E_total_received_est_outbound / ETA_ABLATIVE
                        if ETA_ABLATIVE > 1e-9
                        else 0.0
                    )
                    m_shield_return_start_est = max(
                        MIN_M_SHIELD_REMAINING, m_shield_req_ideal_outbound * 0.5
                    )
                    v_max_est_rep_ret = solve_v_max(
                        optimal_m_fuel_accel,
                        optimal_m_sail_mass,
                        effective_m_magsail_report,
                        m_base_return_est,
                        m_shield_return_start_est,
                        V_E,
                    )
                    if (
                        not np.isnan(v_max_est_rep_ret)
                        and v_max_est_rep_ret > V_F_BRAKING + 1.0
                    ):
                        # (Estimate return distances and energy - full logic)
                        d_accel_est_ret = 0.0
                        d_coast_est_ret = 0.0
                        d_brake_est_ret = 0.0
                        if ACCEL <= 1e-9:
                            raise ValueError("Zero Accel Ret")
                        t_accel_est_ret = v_max_est_rep_ret / ACCEL
                        d_accel_est_ret = 0.5 * ACCEL * t_accel_est_ret**2
                        v_start_brake_est_ret = max(
                            0.8 * v_max_est_rep_ret, V_F_BRAKING + 1.0
                        )
                        A_sail_mag_brake_est_ret = calculate_magsail_area(
                            effective_m_magsail_report,
                            v_start_brake_est_ret,
                            RHO_ISM,
                            B_COIL_MAX,
                            LINEAR_DENSITY,
                            MU_0,
                        )
                        K_drag_brake_est_ret = (
                            0.5 * C_D_MAG * A_sail_mag_brake_est_ret * RHO_ISM
                            if np.isfinite(A_sail_mag_brake_est_ret)
                            and A_sail_mag_brake_est_ret > 0
                            else 0.0
                        )
                        K_drag_brake_est_ret = (
                            K_drag_brake_est_ret
                            if np.isfinite(K_drag_brake_est_ret)
                            else 0.0
                        )
                        mass_est_brake_ret = (
                            m_base_return_est + effective_m_magsail_report + 1e6
                        )
                        v_avg_brake_est_sq_ret = (
                            (v_start_brake_est_ret + V_F_BRAKING) / 2.0
                        ) ** 2
                        avg_accel_brake_est_ret = ACCEL + (
                            K_drag_brake_est_ret * v_avg_brake_est_sq_ret
                        ) / (mass_est_brake_ret + 1e-9)
                        avg_accel_brake_est_ret = max(1e-9, avg_accel_brake_est_ret)
                        t_brake_est_crude_ret = (
                            v_start_brake_est_ret - V_F_BRAKING
                        ) / avg_accel_brake_est_ret
                        d_brake_est_crude_ret = (
                            (v_start_brake_est_ret + V_F_BRAKING)
                            / 2.0
                            * t_brake_est_crude_ret
                            if np.isfinite(t_brake_est_crude_ret)
                            else D_TRAPPIST
                        )
                        d_brake_est_ret = max(
                            0.0,
                            d_brake_est_crude_ret
                            if np.isfinite(d_brake_est_crude_ret)
                            else D_TRAPPIST,
                        )
                        d_brake_est_ret = min(
                            d_brake_est_ret,
                            D_TRAPPIST - d_accel_est_ret
                            if np.isfinite(d_accel_est_ret)
                            else D_TRAPPIST,
                        )
                        d_brake_est_ret = max(0.0, d_brake_est_ret)
                        d_coast_est_ret = max(
                            0.0, D_TRAPPIST - d_accel_est_ret - d_brake_est_ret
                        )
                        if d_accel_est_ret > 0 and v_max_est_rep_ret > 0:
                            E_part = (
                                (
                                    0.125
                                    * RHO_IMPACTORS
                                    * A_SHIELD
                                    / ACCEL
                                    * v_max_est_rep_ret**4
                                )
                                if (ACCEL > 1e-9 and RHO_IMPACTORS > 0 and A_SHIELD > 0)
                                else 0
                            )
                            E_total_received_est_return += (
                                E_part if np.isfinite(E_part) else 0
                            )
                        if d_coast_est_ret > 0:
                            E_part = (
                                (
                                    0.5
                                    * RHO_IMPACTORS
                                    * A_SHIELD
                                    * v_max_est_rep_ret**2
                                    * d_coast_est_ret
                                )
                                if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                                else 0
                            )
                            E_total_received_est_return += (
                                E_part if np.isfinite(E_part) else 0
                            )
                        if d_brake_est_ret > 0:
                            E_part = (
                                (
                                    0.5
                                    * RHO_IMPACTORS
                                    * A_SHIELD
                                    * (
                                        (v_start_brake_est_ret**2 + V_F_BRAKING**2)
                                        / 2.0
                                    )
                                    * d_brake_est_ret
                                )
                                if (RHO_IMPACTORS > 0 and A_SHIELD > 0)
                                else 0
                            )
                            E_total_received_est_return += (
                                E_part if np.isfinite(E_part) else 0
                            )
                        E_total_received_est_return = max(
                            0.0, E_total_received_est_return
                        )
                except Exception as e_est_ret_rep:
                    print(
                        f"  WARN: Return energy estimation failed for report: {e_est_ret_rep}"
                    )
                    E_total_received_est_return = 0.0

            # --- 1c. Calculate Total Required Shield Mass (Report) ---
            report_E_total_rec_est = (
                E_total_received_est_outbound + E_total_received_est_return
            )  # Sum energy
            print(
                f"  Total Estimated Energy (Outbound{'+ Return Approx' if mission_mode == '2' else ''}): {report_E_total_rec_est:.3e} J"
            )
            if ETA_ABLATIVE <= 1e-9:
                raise ValueError("ETA_ABLATIVE must be positive.")
            m_shield_req_ideal_rep = report_E_total_rec_est / ETA_ABLATIVE
            report_m_shield_initial = m_shield_req_ideal_rep * SHIELD_SAFETY_FACTOR
            report_m_shield_initial = min(report_m_shield_initial, MAX_M_SHIELD)
            report_m_shield_initial = max(1.0, report_m_shield_initial)
            print(f"  Calculated Initial Shield Mass: {report_m_shield_initial:.3e} kg")

            # --- Step 2 report: Recalculate Vmax and phases using effective base mass and calculated initial shield ---
            report_v_max = solve_v_max(
                optimal_m_fuel_accel,
                optimal_m_sail_mass,
                effective_m_magsail_report,
                effective_m_base_report,
                report_m_shield_initial,
                V_E,
            )
            if np.isnan(report_v_max) or report_v_max <= V_F_BRAKING:
                raise ValueError("Invalid final v_max for report.")

            # --- Step 3 report: Calculate Acceleration Phase and Coast Start State (Outbound) ---
            if ACCEL <= 1e-9:
                raise ValueError("Zero acceleration")
            report_t_accel = report_v_max / ACCEL
            report_d_accel = 0.5 * ACCEL * report_t_accel**2
            try:
                report_loss_accel = (
                    (0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL))
                    * report_v_max**4
                    if ETA_ABLATIVE > 1e-9 and ACCEL > 1e-9 and report_v_max > 1.0
                    else 0.0
                )
                report_loss_accel = max(
                    0.0,
                    min(
                        report_loss_accel,
                        report_m_shield_initial - MIN_M_SHIELD_REMAINING,
                    ),
                )
            except Exception:
                report_loss_accel = 0.0
            m_shield_at_coast_start_rep = max(
                MIN_M_SHIELD_REMAINING, report_m_shield_initial - report_loss_accel
            )
            m_coasting_mass_start_report = (
                effective_m_base_report
                + m_shield_at_coast_start_rep
                + optimal_m_sail_mass
                + effective_m_magsail_report
                + optimal_m_fuel_brake
            )
            if m_coasting_mass_start_report <= 0:
                raise ValueError("Invalid coast start mass for report.")
            report_a_eff_at_vmax = calculate_magsail_area(
                effective_m_magsail_report,
                report_v_max,
                RHO_ISM,
                B_COIL_MAX,
                LINEAR_DENSITY,
                MU_0,
            )
            report_r_eff_at_vmax = (
                np.sqrt(report_a_eff_at_vmax / np.pi)
                if np.isfinite(report_a_eff_at_vmax) and report_a_eff_at_vmax > 0
                else 0.0
            )
            report_K_coast = (
                0.5 * C_D_MAG * report_a_eff_at_vmax * RHO_ISM
                if np.isfinite(report_a_eff_at_vmax) and report_a_eff_at_vmax > 0
                else 0.0
            )
            report_K_coast = report_K_coast if np.isfinite(report_K_coast) else 0.0

            # --- Find v_start_final_brake (Outbound Report) ---
            v_start_final_brake_report = np.nan
            root_finding_success_outbound = False
            warning_message_outbound = ""
            outbound_calculation_cache = {}
            if report_K_coast <= 1e-30:  # No drag case
                print(
                    "  No coasting drag detected. Setting brake start velocity to v_max."
                )
                v_start_final_brake_report = report_v_max
                root_finding_success_outbound = True
                warning_message_outbound += " (No coasting drag, v_start_brake=v_max)"
                outbound_calculation_cache[report_v_max] = {
                    "t_coast": 0.0,
                    "d_coast": 0.0,
                    "loss_coast": 0.0,
                    "v_start_brake": report_v_max,
                }
                report_m_shield_at_brake_start = m_shield_at_coast_start_rep
                report_m_total_at_brake_start = m_coasting_mass_start_report
                report_a_eff_at_brake_start = calculate_magsail_area(
                    effective_m_magsail_report,
                    report_v_max,
                    RHO_ISM,
                    B_COIL_MAX,
                    LINEAR_DENSITY,
                    MU_0,
                )
                report_K_drag_mag_final_brake = (
                    0.5 * C_D_MAG * report_a_eff_at_brake_start * RHO_ISM
                    if np.isfinite(report_a_eff_at_brake_start)
                    and report_a_eff_at_brake_start > 0
                    else 0.0
                )
                report_K_drag_mag_final_brake = (
                    report_K_drag_mag_final_brake
                    if np.isfinite(report_K_drag_mag_final_brake)
                    else 0.0
                )
                brake_res_no_drag = calculate_final_braking_phase(
                    report_v_max,
                    report_m_total_at_brake_start,
                    report_m_shield_at_brake_start,
                    optimal_m_fuel_brake,
                    effective_m_base_report,
                    optimal_m_sail_mass,
                    effective_m_magsail_report,
                    report_K_drag_mag_final_brake,
                    ACCEL,
                    V_E,
                    V_F_BRAKING,
                    RHO_IMPACTORS,
                    A_SHIELD,
                    ETA_ABLATIVE,
                    MIN_BRAKE_DECEL_EFFECTIVE,
                )
                if not brake_res_no_drag or not brake_res_no_drag.get("success", False):
                    raise ValueError(
                        f"Braking sim failed (no-drag): {brake_res_no_drag.get('message', 'N/A')}"
                    )
                outbound_calculation_cache[report_v_max][
                    "brake_res"
                ] = brake_res_no_drag
            else:  # Drag case
                print(
                    "  Coasting drag detected. Finding optimal brake start velocity..."
                )
                local_v_max_rep = report_v_max
                local_d_accel_rep = report_d_accel
                local_K_coast_rep = report_K_coast
                local_m_total_coast_start_rep = m_coasting_mass_start_report
                local_m_shield_coast_start_rep = m_shield_at_coast_start_rep
                local_fuel_brake_rep = optimal_m_fuel_brake
                local_base_rep = effective_m_base_report
                local_sail_rep = optimal_m_sail_mass
                local_magsail_rep = effective_m_magsail_report
                local_min_brake_req_rep = MIN_BRAKE_DECEL_EFFECTIVE

                def objective_find_v_report(v_start_guess):  # Nested objective
                    if not (V_F_BRAKING < v_start_guess < local_v_max_rep + 1.0):
                        return np.inf
                    d_coast_needed = 0.0
                    loss_coast_est = 0.0
                    t_coast_needed = 0.0
                    m_shield_brake_start_local = local_m_shield_coast_start_rep
                    m_total_brake_start_local = local_m_total_coast_start_rep
                    if (
                        local_K_coast_rep > 1e-30
                        and v_start_guess < local_v_max_rep - 1e-3
                    ):
                        try:  # Coast calculation...
                            if v_start_guess <= 1e-6:
                                return np.inf
                            v_start_c, v_end_c = local_v_max_rep, v_start_guess
                            ratio = v_start_c / v_end_c
                            if ratio <= 1.0:
                                return np.inf
                            t_coast_est_for_loss = (
                                local_m_total_coast_start_rep / local_K_coast_rep
                            ) * (1.0 / v_end_c - 1.0 / v_start_c)
                            t_coast_est_for_loss = (
                                max(0.0, t_coast_est_for_loss)
                                if np.isfinite(t_coast_est_for_loss)
                                else 0.0
                            )
                            v_avg_coast = (v_start_c + v_end_c) / 2.0
                            power_avg_coast = (
                                0.5 * RHO_IMPACTORS * A_SHIELD * v_avg_coast**3
                                if RHO_IMPACTORS > 0
                                and A_SHIELD > 0
                                and v_avg_coast > 1.0
                                else 0.0
                            )
                            loss_coast_est = (
                                (power_avg_coast / ETA_ABLATIVE) * t_coast_est_for_loss
                                if ETA_ABLATIVE > 1e-9 and t_coast_est_for_loss > 0
                                else 0.0
                            )
                            loss_coast_est = max(
                                0.0,
                                min(
                                    loss_coast_est,
                                    local_m_shield_coast_start_rep
                                    - MIN_M_SHIELD_REMAINING,
                                ),
                            )
                            m_avg_coast = (
                                local_m_total_coast_start_rep - loss_coast_est / 2.0
                            )
                            if m_avg_coast <= 0:
                                return np.inf
                            t_coast_needed = (m_avg_coast / local_K_coast_rep) * (
                                1.0 / v_end_c - 1.0 / v_start_c
                            )
                            d_coast_needed = (m_avg_coast / local_K_coast_rep) * np.log(
                                ratio
                            )
                            if (
                                not (
                                    np.isfinite(d_coast_needed)
                                    and np.isfinite(t_coast_needed)
                                )
                                or d_coast_needed < 0
                                or t_coast_needed < 0
                            ):
                                return np.inf
                            m_shield_brake_start_local = max(
                                MIN_M_SHIELD_REMAINING,
                                local_m_shield_coast_start_rep - loss_coast_est,
                            )
                            m_total_brake_start_local = (
                                local_m_total_coast_start_rep - loss_coast_est
                            )
                        except (
                            ValueError,
                            OverflowError,
                            RuntimeWarning,
                            ZeroDivisionError,
                        ):
                            return np.inf
                    if m_shield_brake_start_local < MIN_M_SHIELD_REMAINING - 1e-9:
                        return np.inf
                    a_eff_brake = calculate_magsail_area(
                        local_magsail_rep,
                        v_start_guess,
                        RHO_ISM,
                        B_COIL_MAX,
                        LINEAR_DENSITY,
                        MU_0,
                    )
                    K_drag_brake = (
                        0.5 * C_D_MAG * a_eff_brake * RHO_ISM
                        if np.isfinite(a_eff_brake) and a_eff_brake > 0
                        else 0.0
                    )
                    if not np.isfinite(K_drag_brake):
                        return np.inf
                    brake_res = calculate_final_braking_phase(
                        v_start_guess,
                        m_total_brake_start_local,
                        m_shield_brake_start_local,
                        local_fuel_brake_rep,
                        local_base_rep,
                        local_sail_rep,
                        local_magsail_rep,
                        K_drag_brake,
                        ACCEL,
                        V_E,
                        V_F_BRAKING,
                        RHO_IMPACTORS,
                        A_SHIELD,
                        ETA_ABLATIVE,
                        local_min_brake_req_rep,
                    )
                    if not brake_res or not brake_res.get("success", False):
                        return np.inf
                    d_brake = brake_res["distance"]
                    d_total = local_d_accel_rep + d_coast_needed + d_brake
                    diff = d_total - D_TRAPPIST
                    outbound_calculation_cache[v_start_guess] = {
                        "t_coast": t_coast_needed,
                        "d_coast": d_coast_needed,
                        "loss_coast": loss_coast_est,
                        "brake_res": brake_res,
                        "v_start_brake": v_start_guess,
                    }
                    return diff

                # --- (Root finding execution: brentq + fallback - COMPLETE) ---
                v_low_rep, v_high_rep = V_F_BRAKING + 1.0, report_v_max
                if v_low_rep >= v_high_rep - 1e-3:
                    f_high_only_rep = objective_find_v_report(v_high_rep)
                    if np.isinf(f_high_only_rep):
                        warning_message_outbound += (
                            "WARN_OUT: Edge v_high eval failed. "
                        )
                    elif abs(f_high_only_rep) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake_report = v_high_rep
                        root_finding_success_outbound = True
                    else:
                        warning_message_outbound += (
                            f"WARN_OUT: Edge failed (diff={f_high_only_rep:.3e}). "
                        )
                else:
                    f_low_rep = objective_find_v_report(v_low_rep)
                    f_high_rep = objective_find_v_report(v_high_rep)
                    if np.isinf(f_low_rep) or np.isinf(f_high_rep):
                        if (
                            v_low_rep in outbound_calculation_cache
                            or v_high_rep in outbound_calculation_cache
                        ):
                            warning_message_outbound += (
                                "WARN_OUT: Obj invalid at bound, cache exists. "
                            )
                        else:
                            raise ValueError(
                                "Outbound report root obj invalid at bounds and cache empty."
                            )
                    elif abs(f_low_rep) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake_report = v_low_rep
                        root_finding_success_outbound = True
                    elif abs(f_high_rep) < max(D_TRAPPIST * 1e-5, 1e-3):
                        v_start_final_brake_report = v_high_rep
                        root_finding_success_outbound = True
                    elif np.sign(f_low_rep) == np.sign(f_high_rep):
                        warning_message_outbound += f"WARN_OUT: No sign change (f_low={f_low_rep:.2e}, f_high={f_high_rep:.2e}). "
                        best_v_cache = None
                        min_diff_cache = np.inf
                        for v_guess, data in outbound_calculation_cache.items():
                            if data is not None and "v_start_brake" in data:
                                diff = abs(objective_find_v_report(v_guess))
                            if diff < min_diff_cache:
                                min_diff_cache = diff
                                best_v_cache = v_guess
                        if (
                            best_v_cache is not None
                            and min_diff_cache < D_TRAPPIST * 0.025
                        ):
                            v_start_final_brake_report = best_v_cache
                            root_finding_success_outbound = True
                            warning_message_outbound += (
                                f" Using best cached val (diff={min_diff_cache:.2e}). "
                            )
                    else:  # Signs differ
                        try:
                            sol_v_start_report = root_scalar(
                                objective_find_v_report,
                                bracket=[v_low_rep, v_high_rep],
                                method="brentq",
                                xtol=1e-3,
                                rtol=1e-6,
                            )
                            if sol_v_start_report.converged:
                                v_start_final_brake_report = np.clip(
                                    sol_v_start_report.root, v_low_rep, v_high_rep
                                )
                                root_finding_success_outbound = True
                            else:
                                warning_message_outbound += (
                                    "WARN_OUT: Brentq fail converge. "
                                )
                        except (ValueError, RuntimeError) as e_root_rep:
                            warning_message_outbound += (
                                f"WARN_OUT: Brentq err ({type(e_root_rep).__name__}). "
                            )
                if not root_finding_success_outbound and (
                    "No sign change" not in warning_message_outbound
                    or "Using best cached val" in warning_message_outbound
                ):
                    warning_message_outbound += "Trying fallback. "
                    try:

                        def min_abs_obj_rep(v):
                            obj_val = objective_find_v_report(v)
                            return abs(obj_val) if np.isfinite(obj_val) else np.inf

                        min_res_rep = minimize_scalar(
                            min_abs_obj_rep,
                            bounds=[v_low_rep, v_high_rep],
                            method="bounded",
                            options={"xatol": 1e-2},
                        )
                        if min_res_rep.success and min_res_rep.x is not None:
                            final_obj_val_at_min = objective_find_v_report(
                                min_res_rep.x
                            )
                            if abs(final_obj_val_at_min) < max(D_TRAPPIST * 5e-3, 1.0):
                                v_start_final_brake_report = np.clip(
                                    min_res_rep.x, v_low_rep, v_high_rep
                                )
                                root_finding_success_outbound = True
                                warning_message_outbound += f"Fallback OK (v={v_start_final_brake_report:.3e}). "
                            else:
                                warning_message_outbound += (
                                    f"Fallback fail (diff={final_obj_val_at_min:.2e}). "
                                )
                        else:
                            warning_message_outbound += (
                                "Fallback minimize_scalar failed. "
                            )
                    except Exception as e_min_rep:
                        warning_message_outbound += (
                            f"Fallback err ({type(e_min_rep).__name__}). "
                        )

            # Check final root finding outcome & cache use
            if not root_finding_success_outbound or np.isnan(
                v_start_final_brake_report
            ):
                best_v_cache = None
                min_diff_cache = np.inf
                for v_guess, data in outbound_calculation_cache.items():
                    if data is not None and "v_start_brake" in data:
                        diff = abs(objective_find_v_report(v_guess))
                    if diff < min_diff_cache:
                        min_diff_cache = diff
                        best_v_cache = v_guess
                if best_v_cache is not None and min_diff_cache < D_TRAPPIST * 0.05:
                    print(
                        f"  WARNING: Root finding failed ({warning_message_outbound}). Using cached value ({best_v_cache:.3e})."
                    )
                    v_start_final_brake_report = best_v_cache
                    warning_message_outbound += (
                        f" Used cached v_start_brake (diff={min_diff_cache:.2e})."
                    )
                if (
                    v_start_final_brake_report not in outbound_calculation_cache
                    or outbound_calculation_cache[v_start_final_brake_report] is None
                ):
                    _ = objective_find_v_report(
                        v_start_final_brake_report
                    )  # Ensure cache populated
                else:
                    raise ValueError(
                        f"Failed to determine v_start_brake for outbound report AND cache empty/invalid. {warning_message_outbound}"
                    )
            else:
                print(
                    f"  Determined outbound v_start_brake: {v_start_final_brake_report:.4e} m/s{warning_message_outbound.strip()}"
                )
            # Check cache pop warning only if needed
            final_diff_out = np.nan
            if (
                v_start_final_brake_report not in outbound_calculation_cache
                or outbound_calculation_cache[v_start_final_brake_report] is None
            ):
                final_diff_out = objective_find_v_report(v_start_final_brake_report)
            elif (
                outbound_calculation_cache[v_start_final_brake_report].get("brake_res")
                is None
            ):
                final_diff_out = objective_find_v_report(v_start_final_brake_report)
            if np.isfinite(final_diff_out) and abs(final_diff_out) > max(
                D_TRAPPIST * 1e-4, 1e-2
            ):
                warning_message_outbound += f" CachePopWarn(diff={final_diff_out:.2e}) "

            # --- Final outbound phase using CACHE ---
            print("  Using cached results for final outbound phase calculation...")
            if (
                v_start_final_brake_report not in outbound_calculation_cache
                or outbound_calculation_cache[v_start_final_brake_report] is None
            ):
                raise ValueError("Report cache empty/invalid.")
            cached_data_report = outbound_calculation_cache[v_start_final_brake_report]
            report_d_coast = cached_data_report["d_coast"]
            report_t_coast = cached_data_report["t_coast"]
            report_loss_coast = cached_data_report["loss_coast"]
            brake_result_final = cached_data_report["brake_res"]
            if not brake_result_final or not brake_result_final.get("success"):
                raise ValueError("Cached braking result invalid")
            report_t_final_brake = brake_result_final["time"]
            report_d_final_brake = brake_result_final["distance"]
            report_fuel_used_brake = brake_result_final["fuel_used"]
            report_loss_brake = brake_result_final["shield_lost"]
            report_m_total_end_journey = brake_result_final["final_mass"]
            _shield_mass_at_end_of_brake_phase = brake_result_final["final_shield"]
            # Correct coast details for NO DRAG case
            if report_K_coast <= 1e-30:
                print(
                    "  Recalculating coast distance/time/loss for NO DRAG case (final)..."
                )
                report_d_coast = max(
                    0.0, D_TRAPPIST - report_d_accel - report_d_final_brake
                )
                if report_d_coast > 1e-3:
                    if report_v_max > 1e-3:
                        report_t_coast = report_d_coast / report_v_max
                    else:
                        report_t_coast = np.inf
                    if not np.isfinite(report_t_coast):
                        raise ValueError("Infinite coast time S1 Out")
                    if ETA_ABLATIVE > 1e-9 and report_v_max > 1.0:
                        power_coast_zero_drag = (
                            0.5 * RHO_IMPACTORS * A_SHIELD * report_v_max**3
                        )
                        report_loss_coast = max(
                            0.0,
                            min(
                                (power_coast_zero_drag / ETA_ABLATIVE) * report_t_coast,
                                m_shield_at_coast_start_rep - MIN_M_SHIELD_REMAINING,
                            ),
                        )
                    else:
                        report_loss_coast = 0.0
                else:
                    report_t_coast = 0.0
                    report_loss_coast = 0.0
                if (
                    v_start_final_brake_report in outbound_calculation_cache
                    and outbound_calculation_cache[v_start_final_brake_report]
                    is not None
                ):
                    outbound_calculation_cache[v_start_final_brake_report][
                        "d_coast"
                    ] = report_d_coast
                    outbound_calculation_cache[v_start_final_brake_report][
                        "t_coast"
                    ] = report_t_coast
                    outbound_calculation_cache[v_start_final_brake_report][
                        "loss_coast"
                    ] = report_loss_coast

            # --- Final outbound checks & Calculate Correct Final Shield ---
            print("  Final Outbound Checks...")
            report_t_total_outbound_sec = (
                report_t_accel + report_t_coast + report_t_final_brake
            )
            report_d_total_recalc = (
                report_d_accel + report_d_coast + report_d_final_brake
            )
            if not (
                np.isfinite(report_t_total_outbound_sec)
                and report_t_total_outbound_sec > 0
            ):
                raise ValueError("Invalid total time report.")
            dist_diff_frac_report = (
                abs(report_d_total_recalc - D_TRAPPIST) / D_TRAPPIST
                if D_TRAPPIST > 1
                else abs(report_d_total_recalc - D_TRAPPIST)
            )
            print(
                f"  Final Distance Check: Total Calculated={report_d_total_recalc:.4e} m, Target={D_TRAPPIST:.4e} m, Diff Frac={dist_diff_frac_report:.6f}"
            )
            dist_tolerance_report = 1e-2
            if dist_diff_frac_report > dist_tolerance_report:
                msg = f"Outbound Report Dist mismatch > {dist_tolerance_report*100:.3f}%: {dist_diff_frac_report*100:.6f}%"
                print(f"  WARNING: {msg}")
                warning_message_outbound += (
                    f" DistMismatch({dist_diff_frac_report*100:.3f}%) "
                )
            # Calculate correct final shield mass
            total_shield_lost_outbound = (
                report_loss_accel + report_loss_coast + report_loss_brake
            )
            correct_m_shield_end_journey = (
                report_m_shield_initial - total_shield_lost_outbound
            )
            correct_m_shield_end_journey = max(
                MIN_M_SHIELD_REMAINING, correct_m_shield_end_journey
            )
            report_m_shield_end_journey = (
                correct_m_shield_end_journey  # Use the corrected value
            )
            print(
                f"  Corrected Final Shield Mass (End Outbound): {report_m_shield_end_journey:.3e} kg (Initial={report_m_shield_initial:.3e} - Lost={total_shield_lost_outbound:.3e})"
            )
            if report_m_shield_end_journey <= MIN_M_SHIELD_REMAINING + 1e-3:
                print(
                    f"  WARNING: Shield mass very low or exhausted at end outbound ({report_m_shield_end_journey:.3e} kg)."
                )
                warning_message_outbound += " ShieldExhaustedWarning "
            if use_magsail and effective_m_magsail_report > 1.0:
                if LINEAR_DENSITY > 1e-9:
                    report_r_coil = effective_m_magsail_report / (
                        2 * np.pi * LINEAR_DENSITY
                    )
                    report_a_coil = np.pi * report_r_coil**2
                else:
                    report_r_coil, report_a_coil = np.nan, np.nan
            else:
                report_r_coil, report_a_coil = 0.0, 0.0
            valid_outbound_report = True
            print("  Outbound report recalculation successful.")

        except Exception as e_report:
            print(f"\n--- ERROR DURING OUTBOUND REPORT RECALCULATION ---")
            print(
                f" Optimal Params: m_fuel={optimal_m_fuel_total:.4e}, m_magsail_optim={optimal_m_magsail:.4e}, frac_brake={optimal_fuel_brake_fraction:.4f}"
            )
            try:
                print(f" (Shield Initial Calc: {report_m_shield_initial:.3e} kg)")
            except NameError:
                pass
            try:
                print(f" (Effective Base Mass: {effective_m_base_report:.3e} kg)")
            except NameError:
                pass
                print(f" Error: {type(e_report).__name__} - {e_report}")
                traceback.print_exc()
                valid_outbound_report = False

        # --- Print Detailed Report (Outbound Leg) ---
        if valid_outbound_report:
            outbound_time_years = report_t_total_outbound_sec / SECS_PER_YEAR
            if (
                warning_message_outbound
                and not "(No coasting drag, v_start_brake=v_max)"
                in warning_message_outbound
            ):
                print(
                    "\n--- Outbound Calculation Warnings ---\n"
                    + warning_message_outbound.strip()
                    + "\n--------------------------\n"
                )
            print(
                "\n"
                + "=" * 60
                + "\n--- Optimal Solution: OUTBOUND LEG DETAILS ---\n"
                + "=" * 60
            )
            print(
                f"Optimal Outbound Travel Time:         {outbound_time_years:.4f} years ({report_t_total_outbound_sec:.4e} s)"
            )
            print(
                f"  (Based on optimizing with {'return fuel mass penalty & round-trip shield est.' if mission_mode == '2' else 'one-way mass & shield est.'})"
            )  # Simplified note
            print("\nOptimal Parameters (Outbound Leg):")
            print(
                f"  Total Fuel (Outbound Burn):         {optimal_m_fuel_total:.4e} kg"
            )
            print(
                f"    Accel Fuel (Outbound):            {optimal_m_fuel_accel:.4e} kg"
            )
            print(
                f"    Brake Fuel (Outbound):            {optimal_m_fuel_brake:.4e} kg"
            )
            print(
                f"    Braking Fuel Fraction:            {optimal_fuel_brake_fraction:.4f}"
            )
            print(
                f"  Magsail System Mass:              {effective_m_magsail_report:.4e} kg {report_note}"
            )
            print(
                f"  Initial Shield Mass:              {report_m_shield_initial:.4e} kg (Est. based on E_rec={report_E_total_rec_est:.3e} J)"
            )
            if mission_mode == "2":
                print(
                    f"  Return Fuel Mass Carried:         {extra_mass_return_fuel_report:.4e} kg (Included in effective mass)"
                )
                print(
                    f"  Effective Base Mass Used:         {effective_m_base_report:.4e} kg"
                )
            print("\nTrajectory Phases (Outbound Leg):")
            print(
                f"  Max Velocity (V_max):               {report_v_max:.4e} m/s ({report_v_max/C_LIGHT*100:.4f} %c)"
            )
            print(f"  Acceleration Phase:")
            print(
                f"    Duration (t_accel):               {report_t_accel/SECS_PER_YEAR:.4f} years ({report_t_accel:.3e} s)"
            )
            print(
                f"    Distance (d_accel):               {report_d_accel:.3e} m ({report_d_accel/D_TRAPPIST*100:.2f} % Target)"
            )
            print(f"    Shield Ablated (loss_accel):    {report_loss_accel:.3e} kg")
            print(f"  Coasting Phase:")
            print(f"    Velocity at Coast Start:        {report_v_max:.4e} m/s")
            print(
                f"    Velocity at Brake Start:        {v_start_final_brake_report:.4e} m/s"
            )
            print(
                f"    Duration (t_coast):               {report_t_coast/SECS_PER_YEAR:.4f} years ({report_t_coast:.3e} s)"
            )
            print(
                f"    Distance (d_coast):               {report_d_coast:.3e} m ({report_d_coast/D_TRAPPIST*100:.2f} % Target)"
            )
            print(f"    Shield Ablated (loss_coast):    {report_loss_coast:.3e} kg")
            print(
                f"    Magsail Drag Coeff (K_coast):   {report_K_coast:.3e} N/(m/s)^2 (at V_max)"
            )
            print(f"  Final Braking Phase:")
            print(
                f"    Duration (t_brake):               {report_t_final_brake/SECS_PER_YEAR:.4f} years ({report_t_final_brake:.3e} s)"
            )
            print(
                f"    Distance (d_brake):               {report_d_final_brake:.3e} m ({report_d_final_brake/D_TRAPPIST*100:.2f} % Target)"
            )
            print(
                f"    Propulsive Fuel Used (brake):   {report_fuel_used_brake:.3e} kg"
            )
            print(f"    Shield Ablated (loss_brake):    {report_loss_brake:.3e} kg")
            total_shield_lost_outbound_print = (
                total_shield_lost_outbound
                if np.isfinite(total_shield_lost_outbound)
                else np.nan
            )
            percent_shield_lost = (
                (total_shield_lost_outbound / report_m_shield_initial * 100)
                if np.isfinite(total_shield_lost_outbound)
                and report_m_shield_initial > 1e-9
                else np.nan
            )
            print(
                f"  Total Shield Ablated (Outbound):    {total_shield_lost_outbound_print:.3e} kg ({percent_shield_lost:.2f} % of initial)"
            )
            print(
                f"Final Shield Mass Remaining:          {report_m_shield_end_journey:.3e} kg"
            )
            print(
                f"Final Mass (End of Outbound):         {report_m_total_end_journey:.4e} kg"
            )
            final_mass_components = (
                M_BASE
                + report_m_shield_end_journey
                + optimal_m_sail_mass
                + effective_m_magsail_report
                + (extra_mass_return_fuel_report if mission_mode == "2" else 0.0)
            )
            print(
                f"  (Check: Base+FinalShield+Sail+Mag+ReturnFuel = {final_mass_components:.3e} kg vs ODE Final Mass={report_m_total_end_journey:.3e} kg)"
            )
            if use_magsail and effective_m_magsail_report > 1.0:
                print("\nMagsail Details (Outbound):")
                # ... (print magsail details) ...
            print("\nSanity Checks (Outbound):")
            print(
                f"  Total Time: {report_t_total_outbound_sec:.4e} s vs Objective: {min_time_objective_val:.4e} s (Diff: {(report_t_total_outbound_sec - min_time_objective_val):.2e} s)"
            )
            total_dist_final = report_d_accel + report_d_coast + report_d_final_brake
            print(
                f"  Total Distance: {total_dist_final:.5e} m vs Target: {D_TRAPPIST:.5e} m (Diff: {(total_dist_final - D_TRAPPIST):.3e} m)"
            )
            final_v_report = (
                V_F_BRAKING
                if isinstance(brake_result_final, dict)
                and brake_result_final.get("success", False)
                else np.nan
            )
            print(
                f"  Final Velocity: {final_v_report:.1f} m/s vs Target: {V_F_BRAKING:.1f} m/s"
            )
            # Orbital insertion at TRAPPIST-1e
            print(
                f"  TRAPPIST-1e orbital insertion Δv: {TRAPPIST1_E_INSERT_DV/1e3:.1f} km/s "
                f"(not included in trajectory optimisation)"
            )
            # Orbital insertion at TRAPPIST-1e
            print(
                f"  TRAPPIST-1e orbital insertion delta-v: {TRAPPIST1_E_INSERT_DV/1e3:.1f} km/s"
            )

            # ===========================================================
            # --- Calculate Return Trip (Standard Only) ---
            # ===========================================================
            t_total_return_sec = np.nan
            total_mission_time_years = np.nan
            return_trip_success = False
            return_error_msg = "Return trip not applicable or failed."
            m_final_after_return = np.nan
            m_shield_final_after_return = np.nan

            # --- MODE 2: STANDARD ROUND TRIP ---
            if IS_ROUND_TRIP_STANDARD:  # Only execute if Mode 2
                print(
                    "\n"
                    + "=" * 60
                    + "\n--- Calculating RETURN LEG DETAILS (Standard) ---\n"
                    + "=" * 60
                    + "\n"
                )
                v_max_return = np.nan
                t_accel_return = np.nan
                d_accel_return = np.nan
                loss_accel_return = np.nan
                m_shield_at_coast_start_return = np.nan
                m_total_at_coast_start_return = np.nan
                K_drag_coast_return = np.nan
                v_start_final_brake_return = np.nan
                t_coast_return = np.nan
                d_coast_return = np.nan
                loss_coast_return = np.nan
                t_brake_return = np.nan
                d_brake_return = np.nan
                fuel_used_brake_return = np.nan
                loss_brake_return = np.nan
                warning_message_ret = ""
                m_shield_start_return = np.nan
                m_fuel_return_total = np.nan
                m_fuel_return_accel = np.nan
                m_fuel_return_brake = np.nan
                try:
                    # Respect the user's choice: full base (payload+structure)
                    # if payload returns, otherwise only the structure.
                    m_base_return = M_BASE if cfg.return_payload else M_STRUCTURE
                    m_shield_start_return = (
                        report_m_shield_end_journey  # Corrected remaining shield
                    )
                    print(
                        f"  Starting return leg with base mass: {m_base_return:.3e} kg "
                        f"(payload {'included' if cfg.return_payload else 'dropped'})"
                    )
                    print(
                        f"  Starting return leg with shield mass: {m_shield_start_return:.3e} kg"
                    )
                    if m_shield_start_return < MIN_M_SHIELD_REMAINING:
                        raise ValueError(
                            f"Insufficient shield for return ({m_shield_start_return:.3e})"
                        )
                    effective_m_magsail_return = effective_m_magsail_report
                    m_sail_mass_return = optimal_m_sail_mass
                    m_fuel_return_total = optimal_m_fuel_total
                    fuel_brake_fraction_return = optimal_fuel_brake_fraction
                    m_fuel_return_accel = m_fuel_return_total * (
                        1 - fuel_brake_fraction_return
                    )
                    m_fuel_return_brake = (
                        m_fuel_return_total * fuel_brake_fraction_return
                    )
                    mass_initial_accel_ret = (
                        m_base_return
                        + m_shield_start_return
                        + m_sail_mass_return
                        + effective_m_magsail_return
                        + m_fuel_return_total
                    )
                    if m_fuel_return_accel <= 1e-3:
                        raise ValueError("Insufficient accel fuel ret.")
                    v_max_return = solve_v_max(
                        m_fuel_return_accel,
                        m_sail_mass_return,
                        effective_m_magsail_return,
                        m_base_return,
                        m_shield_start_return,
                        V_E,
                    )
                    if np.isnan(v_max_return) or v_max_return <= V_F_BRAKING + 1.0:
                        raise ValueError(f"Invalid v_max return ({v_max_return:.3e})")
                    if ACCEL <= 1e-9:
                        raise ValueError("Zero Accel Ret")
                    t_accel_return = v_max_return / ACCEL
                    d_accel_return = 0.5 * ACCEL * t_accel_return**2
                    try:
                        loss_accel_return = (
                            (0.125 * RHO_IMPACTORS * A_SHIELD / (ETA_ABLATIVE * ACCEL))
                            * v_max_return**4
                            if ETA_ABLATIVE > 1e-9
                            and ACCEL > 1e-9
                            and v_max_return > 1.0
                            else 0.0
                        )
                        loss_accel_return = max(
                            0.0,
                            min(
                                loss_accel_return,
                                m_shield_start_return - MIN_M_SHIELD_REMAINING,
                            ),
                        )
                    except Exception:
                        loss_accel_return = 0.0
                    m_shield_at_coast_start_return = max(
                        MIN_M_SHIELD_REMAINING,
                        m_shield_start_return - loss_accel_return,
                    )
                    if m_shield_at_coast_start_return <= MIN_M_SHIELD_REMAINING + 1e-3:
                        print(
                            f"  WARNING: Shield likely exhausted during return acceleration (Start={m_shield_start_return:.3e}, Loss={loss_accel_return:.3e}, Remaining={m_shield_at_coast_start_return:.3e})"
                        )
                    m_total_at_coast_start_return = (
                        m_base_return
                        + m_shield_at_coast_start_return
                        + m_sail_mass_return
                        + effective_m_magsail_return
                        + m_fuel_return_brake
                    )
                    if m_total_at_coast_start_return <= 0:
                        raise ValueError(f"Invalid mass start return coast")
                    a_eff_at_vmax_return = calculate_magsail_area(
                        effective_m_magsail_return,
                        v_max_return,
                        RHO_ISM,
                        B_COIL_MAX,
                        LINEAR_DENSITY,
                        MU_0,
                    )
                    K_drag_coast_return = (
                        0.5 * C_D_MAG * a_eff_at_vmax_return * RHO_ISM
                        if np.isfinite(a_eff_at_vmax_return)
                        and a_eff_at_vmax_return > 0
                        else 0.0
                    )
                    if not np.isfinite(K_drag_coast_return):
                        K_drag_coast_return = 0.0
                    v_start_final_brake_return = np.nan
                    root_finding_success_ret = False
                    return_calculation_cache = {}
                    if K_drag_coast_return <= 1e-30:  # No drag case
                        print("  No coasting drag detected for return...")
                        v_start_final_brake_return = v_max_return
                        root_finding_success_ret = True
                        warning_message_ret += " (No coasting drag ret)"
                        return_calculation_cache[v_max_return] = {
                            "t_coast": 0.0,
                            "d_coast": 0.0,
                            "loss_coast": 0.0,
                            "v_start_brake": v_max_return,
                        }
                        m_shield_brake_start_ret = m_shield_at_coast_start_return
                        m_total_brake_start_ret = m_total_at_coast_start_return
                        a_eff_brake_start_ret = calculate_magsail_area(
                            effective_m_magsail_return,
                            v_max_return,
                            RHO_ISM,
                            B_COIL_MAX,
                            LINEAR_DENSITY,
                            MU_0,
                        )
                        K_drag_brake_ret = (
                            0.5 * C_D_MAG * a_eff_brake_start_ret * RHO_ISM
                            if np.isfinite(a_eff_brake_start_ret)
                            and a_eff_brake_start_ret > 0
                            else 0.0
                        )
                        if not np.isfinite(K_drag_brake_ret):
                            K_drag_brake_ret = 0.0
                        brake_res_ret_no_drag = calculate_final_braking_phase(
                            v_max_return,
                            m_total_brake_start_ret,
                            m_shield_brake_start_ret,
                            m_fuel_return_brake,
                            m_base_return,
                            m_sail_mass_return,
                            effective_m_magsail_return,
                            K_drag_brake_ret,
                            ACCEL,
                            V_E,
                            V_F_BRAKING,
                            RHO_IMPACTORS,
                            A_SHIELD,
                            ETA_ABLATIVE,
                            MIN_BRAKE_DECEL_EFFECTIVE,
                        )
                        if not brake_res_ret_no_drag or not brake_res_ret_no_drag.get(
                            "success", False
                        ):
                            raise ValueError(
                                f"Return braking failed (no-drag): {brake_res_ret_no_drag.get('message', 'N/A')}"
                            )
                        return_calculation_cache[v_max_return][
                            "brake_res"
                        ] = brake_res_ret_no_drag
                    else:  # Drag case
                        print(
                            "  Coasting drag detected for return. Finding optimal return brake start velocity..."
                        )
                        local_m_base_ret = m_base_return
                        local_m_sail_ret = m_sail_mass_return
                        local_m_magsail_ret = effective_m_magsail_return
                        local_m_shield_coast_start_ret = m_shield_at_coast_start_return
                        local_m_total_coast_start_ret = m_total_at_coast_start_return
                        local_fuel_brake_ret = m_fuel_return_brake
                        local_K_drag_coast_ret = K_drag_coast_return
                        local_v_max_ret = v_max_return
                        local_d_accel_ret = d_accel_return
                        local_min_brake_req_ret = MIN_BRAKE_DECEL_EFFECTIVE

                        def objective_find_v_return(
                            v_start_guess_ret,
                        ):  # Nested function for return root finding
                            if not (
                                V_F_BRAKING < v_start_guess_ret < local_v_max_ret + 1.0
                            ):
                                return np.inf
                            d_coast_needed_ret = 0.0
                            loss_coast_est_ret = 0.0
                            t_coast_needed_ret = 0.0
                            m_shield_brake_start_ret_local = (
                                local_m_shield_coast_start_ret
                            )
                            m_total_brake_start_ret_local = (
                                local_m_total_coast_start_ret
                            )
                            if (
                                local_K_drag_coast_ret > 1e-30
                                and v_start_guess_ret < local_v_max_ret - 1e-3
                            ):
                                try:
                                    if v_start_guess_ret <= 1e-6:
                                        return np.inf
                                    v_start_c, v_end_c = (
                                        local_v_max_ret,
                                        v_start_guess_ret,
                                    )
                                    ratio = v_start_c / v_end_c
                                    if ratio <= 1.0:
                                        return np.inf
                                    t_coast_est_ret_local = (
                                        local_m_total_coast_start_ret
                                        / local_K_drag_coast_ret
                                    ) * (1.0 / v_end_c - 1.0 / v_start_c)
                                    t_coast_est_ret_local = (
                                        max(0.0, t_coast_est_ret_local)
                                        if np.isfinite(t_coast_est_ret_local)
                                        else 0.0
                                    )
                                    v_avg_coast_ret_local = (v_start_c + v_end_c) / 2.0
                                    power_avg_coast_ret_local = (
                                        0.5
                                        * RHO_IMPACTORS
                                        * A_SHIELD
                                        * v_avg_coast_ret_local**3
                                        if RHO_IMPACTORS > 0
                                        and A_SHIELD > 0
                                        and v_avg_coast_ret_local > 1.0
                                        else 0.0
                                    )
                                    loss_coast_est_ret = (
                                        (power_avg_coast_ret_local / ETA_ABLATIVE)
                                        * t_coast_est_ret_local
                                        if ETA_ABLATIVE > 1e-9
                                        and t_coast_est_ret_local > 0
                                        else 0.0
                                    )
                                    loss_coast_est_ret = max(
                                        0.0,
                                        min(
                                            loss_coast_est_ret,
                                            local_m_shield_coast_start_ret
                                            - MIN_M_SHIELD_REMAINING,
                                        ),
                                    )
                                    m_avg_coast_ret = (
                                        local_m_total_coast_start_ret
                                        - loss_coast_est_ret / 2.0
                                    )
                                    if m_avg_coast_ret <= 0:
                                        return np.inf
                                    t_coast_needed_ret = (
                                        m_avg_coast_ret / local_K_drag_coast_ret
                                    ) * (1.0 / v_end_c - 1.0 / v_start_c)
                                    d_coast_needed_ret = (
                                        m_avg_coast_ret / local_K_drag_coast_ret
                                    ) * np.log(ratio)
                                    if (
                                        not (
                                            np.isfinite(d_coast_needed_ret)
                                            and np.isfinite(t_coast_needed_ret)
                                        )
                                        or d_coast_needed_ret < 0
                                        or t_coast_needed_ret < 0
                                    ):
                                        return np.inf
                                    m_shield_brake_start_ret_local = max(
                                        MIN_M_SHIELD_REMAINING,
                                        local_m_shield_coast_start_ret
                                        - loss_coast_est_ret,
                                    )
                                    m_total_brake_start_ret_local = (
                                        local_m_total_coast_start_ret
                                        - loss_coast_est_ret
                                    )
                                except (
                                    ValueError,
                                    OverflowError,
                                    RuntimeWarning,
                                    ZeroDivisionError,
                                ):
                                    return np.inf
                            if (
                                m_shield_brake_start_ret_local
                                < MIN_M_SHIELD_REMAINING - 1e-9
                            ):
                                return np.inf
                            a_eff_brake_start_ret = calculate_magsail_area(
                                local_m_magsail_ret,
                                v_start_guess_ret,
                                RHO_ISM,
                                B_COIL_MAX,
                                LINEAR_DENSITY,
                                MU_0,
                            )
                            K_drag_brake_ret_local = (
                                0.5 * C_D_MAG * a_eff_brake_start_ret * RHO_ISM
                                if np.isfinite(a_eff_brake_start_ret)
                                and a_eff_brake_start_ret > 0
                                else 0.0
                            )
                            if not np.isfinite(K_drag_brake_ret_local):
                                return np.inf
                            brake_phase_result_ret = calculate_final_braking_phase(
                                v_start_guess_ret,
                                m_total_brake_start_ret_local,
                                m_shield_brake_start_ret_local,
                                local_fuel_brake_ret,
                                local_m_base_ret,
                                local_m_sail_ret,
                                local_m_magsail_ret,
                                K_drag_brake_ret_local,
                                ACCEL,
                                V_E,
                                V_F_BRAKING,
                                RHO_IMPACTORS,
                                A_SHIELD,
                                ETA_ABLATIVE,
                                local_min_brake_req_ret,
                            )
                            if (
                                not brake_phase_result_ret
                                or not brake_phase_result_ret.get("success", False)
                            ):
                                return np.inf
                            d_brake_final_ret = brake_phase_result_ret["distance"]
                            d_total_guess_ret = (
                                local_d_accel_ret
                                + d_coast_needed_ret
                                + d_brake_final_ret
                            )
                            diff_ret = d_total_guess_ret - D_TRAPPIST
                            return_calculation_cache[v_start_guess_ret] = {
                                "v_start_brake": v_start_guess_ret,
                                "d_coast": d_coast_needed_ret,
                                "t_coast": t_coast_needed_ret,
                                "loss_coast": loss_coast_est_ret,
                                "brake_res": brake_phase_result_ret,
                            }
                            return diff_ret

                        # --- (Root finding execution: brentq + fallback - COMPLETE) ---
                        v_low_ret, v_high_ret = V_F_BRAKING + 1.0, v_max_return
                        if v_low_ret >= v_high_ret - 1e-3:  # Edge case
                            f_high_only_ret = objective_find_v_return(v_high_ret)
                            if np.isinf(f_high_only_ret):
                                warning_message_ret += (
                                    "WARN_RET: Edge v_high eval failed. "
                                )
                            elif abs(f_high_only_ret) < max(D_TRAPPIST * 1e-5, 1e-3):
                                v_start_final_brake_return = v_high_ret
                                root_finding_success_ret = True
                            else:
                                warning_message_ret += f"WARN_RET: Edge failed (diff={f_high_only_ret:.3e}). "
                        else:  # Normal case
                            f_low_ret = objective_find_v_return(v_low_ret)
                            f_high_ret = objective_find_v_return(v_high_ret)
                            if np.isinf(f_low_ret) or np.isinf(f_high_ret):
                                if (
                                    v_low_ret in return_calculation_cache
                                    or v_high_ret in return_calculation_cache
                                ):
                                    warning_message_ret += (
                                        "WARN_RET: Obj invalid at bound, cache exists. "
                                    )
                                else:
                                    raise ValueError(
                                        "Return root obj invalid at bounds and cache empty."
                                    )
                            elif abs(f_low_ret) < max(D_TRAPPIST * 1e-5, 1e-3):
                                v_start_final_brake_return = v_low_ret
                                root_finding_success_ret = True
                            elif abs(f_high_ret) < max(D_TRAPPIST * 1e-5, 1e-3):
                                v_start_final_brake_return = v_high_ret
                                root_finding_success_ret = True
                            elif np.sign(f_low_ret) == np.sign(
                                f_high_ret
                            ):  # No sign change
                                warning_message_ret += f"WARN_RET: No sign change (f_low={f_low_ret:.2e}, f_high={f_high_ret:.2e}). "
                                best_v_cache = None
                                min_diff_cache = np.inf
                                for v_guess, data in return_calculation_cache.items():
                                    if data is not None and "v_start_brake" in data:
                                        diff = abs(objective_find_v_return(v_guess))
                                    if diff < min_diff_cache:
                                        min_diff_cache = diff
                                        best_v_cache = v_guess
                                if (
                                    best_v_cache is not None
                                    and min_diff_cache < D_TRAPPIST * 0.025
                                ):
                                    v_start_final_brake_return = best_v_cache
                                    root_finding_success_ret = True
                                    warning_message_ret += f" Using best cached val (diff={min_diff_cache:.2e}). "
                                # else: Failure handled later
                            else:  # Signs differ, try brentq
                                try:
                                    sol_v_start_ret = root_scalar(
                                        objective_find_v_return,
                                        bracket=[v_low_ret, v_high_ret],
                                        method="brentq",
                                        xtol=1e-3,
                                        rtol=1e-6,
                                    )
                                    if sol_v_start_ret.converged:
                                        v_start_final_brake_return = np.clip(
                                            sol_v_start_ret.root, v_low_ret, v_high_ret
                                        )
                                        root_finding_success_ret = True
                                    else:
                                        warning_message_ret += (
                                            "WARN_RET: Brentq fail converge. "
                                        )
                                except (ValueError, RuntimeError) as e_root_ret:
                                    warning_message_ret += f"WARN_RET: Brentq err ({type(e_root_ret).__name__}). "
                        # Fallback
                        if not root_finding_success_ret and (
                            "No sign change" not in warning_message_ret
                            or "Using best cached val" in warning_message_ret
                        ):
                            warning_message_ret += "Trying fallback. "
                            try:

                                def min_abs_obj_ret(v):
                                    obj_val = objective_find_v_return(v)
                                    return (
                                        abs(obj_val) if np.isfinite(obj_val) else np.inf
                                    )

                                min_res_ret = minimize_scalar(
                                    min_abs_obj_ret,
                                    bounds=[v_low_ret, v_high_ret],
                                    method="bounded",
                                    options={"xatol": 1e-2},
                                )
                                if min_res_ret.success and min_res_ret.x is not None:
                                    final_obj_val_at_min_ret = objective_find_v_return(
                                        min_res_ret.x
                                    )
                                    if abs(final_obj_val_at_min_ret) < max(
                                        D_TRAPPIST * 5e-3, 1.0
                                    ):
                                        v_start_final_brake_return = np.clip(
                                            min_res_ret.x, v_low_ret, v_high_ret
                                        )
                                        root_finding_success_ret = True
                                        warning_message_ret += f"Fallback OK (v={v_start_final_brake_return:.3e}). "
                                    else:
                                        warning_message_ret += f"Fallback fail (diff={final_obj_val_at_min_ret:.2e}). "
                                else:
                                    warning_message_ret += (
                                        "Fallback minimize_scalar failed. "
                                    )
                            except Exception as e_min_ret:
                                warning_message_ret += (
                                    f"Fallback err ({type(e_min_ret).__name__}). "
                                )
                        # --- FIN LÓGICA COMPLETA ROOT FINDING (Vuelta Standard) ---

                    # Check final root finding outcome & cache use
                    if not root_finding_success_ret or np.isnan(
                        v_start_final_brake_return
                    ):
                        best_v_cache = None
                        min_diff_cache = np.inf
                        for v_guess, data in return_calculation_cache.items():
                            if data is not None and "v_start_brake" in data:
                                diff = abs(objective_find_v_return(v_guess))
                            if diff < min_diff_cache:
                                min_diff_cache = diff
                                best_v_cache = v_guess
                        if (
                            best_v_cache is not None
                            and min_diff_cache < D_TRAPPIST * 0.05
                        ):
                            print(
                                f"  WARN_RET: Root finding failed. Using cached value ({best_v_cache:.3e})."
                            )
                            v_start_final_brake_return = best_v_cache
                            warning_message_ret += f" Used cached v_start_brake (diff={min_diff_cache:.2e})."
                        if (
                            v_start_final_brake_return not in return_calculation_cache
                            or return_calculation_cache[v_start_final_brake_return]
                            is None
                        ):
                            _ = objective_find_v_return(
                                v_start_final_brake_return
                            )  # Ensure cache populated
                        else:
                            raise ValueError(
                                f"Failed to determine v_start_brake return AND cache empty/invalid. {warning_message_ret}"
                            )
                    else:
                        print(
                            f"  Determined return v_start_brake: {v_start_final_brake_return:.4e} m/s{warning_message_ret.strip()}"
                        )
                    # Initialize final_diff_ret before potential use in check
                    final_diff_ret = np.nan
                    if (
                        v_start_final_brake_return not in return_calculation_cache
                        or return_calculation_cache[v_start_final_brake_return] is None
                    ):
                        final_diff_ret = objective_find_v_return(
                            v_start_final_brake_return
                        )
                    elif (
                        return_calculation_cache[v_start_final_brake_return].get(
                            "brake_res"
                        )
                        is None
                    ):
                        final_diff_ret = objective_find_v_return(
                            v_start_final_brake_return
                        )
                    # Commented out the check that caused the NameError before, as root success check should suffice
                    # if np.isfinite(final_diff_ret) and abs(final_diff_ret) > max(D_TRAPPIST * 1e-4, 1e-2):
                    #      warning_message_ret += f" CachePopWarn(diff={final_diff_ret:.2e}) "

                    # --- Final Return Phase Calculations using CACHE ---
                    print(
                        "  Using cached results for final return phase calculation..."
                    )
                    if (
                        v_start_final_brake_return not in return_calculation_cache
                        or return_calculation_cache[v_start_final_brake_return] is None
                    ):
                        raise ValueError("Return cache empty/invalid.")
                    final_cached_data_return = return_calculation_cache[
                        v_start_final_brake_return
                    ]
                    t_coast_return = final_cached_data_return["t_coast"]
                    d_coast_return = final_cached_data_return["d_coast"]
                    loss_coast_return = final_cached_data_return["loss_coast"]
                    brake_result_final_return = final_cached_data_return["brake_res"]
                    t_brake_return = brake_result_final_return["time"]
                    d_brake_return = brake_result_final_return["distance"]
                    fuel_used_brake_return = brake_result_final_return["fuel_used"]
                    loss_brake_return = brake_result_final_return["shield_lost"]
                    m_final_after_return = brake_result_final_return["final_mass"]
                    _m_shield_from_ode_end = brake_result_final_return["final_shield"]

                    # Correct coast details for no-drag return
                    if K_drag_coast_return <= 1e-30:
                        print(
                            "  Recalculating return coast distance/time/loss for NO DRAG case (final check)..."
                        )
                        d_coast_return = max(
                            0.0, D_TRAPPIST - d_accel_return - d_brake_return
                        )
                        if d_coast_return > 1e-3:
                            if v_max_return > 1e-3:
                                t_coast_return = d_coast_return / v_max_return
                            else:
                                t_coast_return = np.inf
                            if not np.isfinite(t_coast_return):
                                raise ValueError("Infinite return coast time")
                            if ETA_ABLATIVE > 1e-9 and v_max_return > 1.0:
                                power_coast_no_drag_ret = (
                                    0.5 * RHO_IMPACTORS * A_SHIELD * v_max_return**3
                                )
                                loss_coast_no_drag_ret = (
                                    power_coast_no_drag_ret / ETA_ABLATIVE
                                ) * t_coast_return
                                loss_coast_return = max(
                                    0.0,
                                    min(
                                        loss_coast_no_drag_ret,
                                        m_shield_at_coast_start_return
                                        - MIN_M_SHIELD_REMAINING,
                                    ),
                                )
                            else:
                                loss_coast_return = 0.0
                        else:
                            t_coast_return = 0.0
                            loss_coast_return = 0.0
                        if (
                            v_start_final_brake_return in return_calculation_cache
                            and return_calculation_cache[v_start_final_brake_return]
                            is not None
                        ):
                            return_calculation_cache[v_start_final_brake_return][
                                "d_coast"
                            ] = d_coast_return
                            return_calculation_cache[v_start_final_brake_return][
                                "t_coast"
                            ] = t_coast_return
                            return_calculation_cache[v_start_final_brake_return][
                                "loss_coast"
                            ] = loss_coast_return

                    # Final Checks for Standard Return Trip
                    print("  Final Return Checks...")
                    t_total_return_sec = (
                        t_accel_return + t_coast_return + t_brake_return
                    )
                    d_total_return_calc = (
                        d_accel_return + d_coast_return + d_brake_return
                    )
                    if not (np.isfinite(t_total_return_sec) and t_total_return_sec > 0):
                        raise ValueError(
                            f"Invalid total time return: {t_total_return_sec:.3e}"
                        )
                    dist_diff_frac_ret = (
                        abs(d_total_return_calc - D_TRAPPIST) / D_TRAPPIST
                        if D_TRAPPIST > 1
                        else abs(d_total_return_calc - D_TRAPPIST)
                    )
                    print(
                        f"  Final Return Distance Check: Total Calculated={d_total_return_calc:.4e} m, Target={D_TRAPPIST:.4e} m, Diff Frac={dist_diff_frac_ret:.6f}"
                    )
                    dist_tolerance_ret = 3e-3
                    if dist_diff_frac_ret > dist_tolerance_ret:
                        msg = f"Return trip distance mismatch > {dist_tolerance_ret*100:.3f}%"
                        print(f"  WARNING: {msg}")
                        warning_message_ret += (
                            f" DistMismatch({dist_diff_frac_ret*100:.3f}%) "
                        )

                    # Correct the final shield mass calculation for report
                    total_shield_lost_return_calc = (
                        loss_accel_return + loss_coast_return + loss_brake_return
                    )
                    correct_m_shield_final_after_return = max(
                        MIN_M_SHIELD_REMAINING,
                        m_shield_start_return - total_shield_lost_return_calc,
                    )
                    m_shield_final_after_return = (
                        correct_m_shield_final_after_return  # Use corrected value
                    )
                    print(
                        f"  Corrected Final Return Shield Mass: {m_shield_final_after_return:.3e} kg"
                    )

                    if (
                        m_shield_final_after_return < MIN_M_SHIELD_REMAINING + 1e-3
                    ):  # Check corrected value
                        raise ValueError(
                            f"Shield mass exhausted! Final Corrected: {m_shield_final_after_return:.3e} kg"
                        )
                    else:
                        return_trip_success = True
                        print("\nReturn trip calculation successful.")
                        if (
                            warning_message_ret
                            and not "(No coasting drag ret)" in warning_message_ret
                        ):
                            print(f"  (With warnings: {warning_message_ret.strip()})")

                except Exception as e_return:
                    print(
                        f"\n--- ERROR DURING STANDARD RETURN TRIP CALCULATION ---\n Error: {type(e_return).__name__} - {e_return}"
                    )
                    traceback.print_exc()
                    return_trip_success = False
                    return_error_msg = f"Exception: {e_return}"
                    t_total_return_sec = np.nan

                # --- Print Detailed Report (Return Leg - Standard) ---
                return_time_years = (
                    t_total_return_sec / SECS_PER_YEAR
                    if np.isfinite(t_total_return_sec)
                    else np.nan
                )
                print(
                    "\n"
                    + "=" * 60
                    + "\n--- RETURN LEG DETAILS (Standard) ---\n"
                    + "=" * 60
                )
                if not return_trip_success:
                    print(f"!!! RETURN TRIP FAILED: {return_error_msg} !!!\n")
                print(
                    f"Return Trip Travel Time:            {return_time_years:.4f} years ({t_total_return_sec:.4e} s)"
                )
                print("\nReturn Leg Parameters:")
                m_shield_start_print = (
                    m_shield_start_return
                    if "m_shield_start_return" in locals()
                    and np.isfinite(m_shield_start_return)
                    else np.nan
                )
                m_fuel_total_print = (
                    m_fuel_return_total
                    if "m_fuel_return_total" in locals()
                    and np.isfinite(m_fuel_return_total)
                    else np.nan
                )
                m_fuel_accel_print = (
                    m_fuel_return_accel
                    if "m_fuel_return_accel" in locals()
                    and np.isfinite(m_fuel_return_accel)
                    else np.nan
                )
                m_fuel_brake_print = (
                    m_fuel_return_brake
                    if "m_fuel_return_brake" in locals()
                    and np.isfinite(m_fuel_return_brake)
                    else np.nan
                )
                print(
                    f"  Initial Shield Mass (Start Return): {m_shield_start_print:.4e} kg"
                )
                print(
                    f"  Total Fuel (Return Burn):           {m_fuel_total_print:.4e} kg"
                )
                print(
                    f"    Accel Fuel (Return):              {m_fuel_accel_print:.4e} kg"
                )
                print(
                    f"    Brake Fuel (Return):              {m_fuel_brake_print:.4e} kg"
                )
                print("\nTrajectory Phases (Return Leg):")
                v_max_ret_print = (
                    v_max_return
                    if "v_max_return" in locals() and np.isfinite(v_max_return)
                    else np.nan
                )
                print(
                    f"  Max Velocity (V_max_ret):           {v_max_ret_print:.4e} m/s ({v_max_ret_print/C_LIGHT*100:.4f} %c)"
                )
                print(f"  Acceleration Phase (Return):")
                t_accel_ret_yr = (
                    t_accel_return / SECS_PER_YEAR
                    if np.isfinite(t_accel_return)
                    else np.nan
                )
                print(
                    f"    Duration (t_accel_ret):           {t_accel_ret_yr:.4f} years ({t_accel_return:.3e} s)"
                )
                print(
                    f"    Distance (d_accel_ret):           {d_accel_return:.3e} m ({d_accel_return/D_TRAPPIST*100:.2f} % Target)"
                )
                print(
                    f"    Shield Ablated (loss_accel_ret): {loss_accel_return:.3e} kg"
                )
                print(f"  Coasting Phase (Return):")
                print(f"    Velocity at Coast Start:        {v_max_ret_print:.4e} m/s")
                print(
                    f"    Velocity at Brake Start:        {v_start_final_brake_return:.4e} m/s"
                )
                t_coast_ret_yr = (
                    t_coast_return / SECS_PER_YEAR
                    if np.isfinite(t_coast_return)
                    else np.nan
                )
                print(
                    f"    Duration (t_coast_ret):           {t_coast_ret_yr:.4f} years ({t_coast_return:.3e} s)"
                )
                print(
                    f"    Distance (d_coast_ret):           {d_coast_return:.3e} m ({d_coast_return/D_TRAPPIST*100:.2f} % Target)"
                )
                print(
                    f"    Shield Ablated (loss_coast_ret): {loss_coast_return:.3e} kg"
                )
                print(
                    f"    Magsail Drag Coeff (K_coast_ret):{K_drag_coast_return:.3e} N/(m/s)^2 (at V_max_ret)"
                )
                print(f"  Final Braking Phase (Return):")
                t_brake_ret_yr = (
                    t_brake_return / SECS_PER_YEAR
                    if np.isfinite(t_brake_return)
                    else np.nan
                )
                print(
                    f"    Duration (t_brake_ret):           {t_brake_ret_yr:.4f} years ({t_brake_return:.3e} s)"
                )
                print(
                    f"    Distance (d_brake_ret):           {d_brake_return:.3e} m ({d_brake_return/D_TRAPPIST*100:.2f} % Target)"
                )
                print(
                    f"    Propulsive Fuel Used (brake_ret):{fuel_used_brake_return:.3e} kg"
                )
                print(
                    f"    Shield Ablated (loss_brake_ret): {loss_brake_return:.3e} kg"
                )
                total_shield_lost_return_print = (
                    total_shield_lost_return_calc
                    if np.isfinite(total_shield_lost_return_calc)
                    else np.nan
                )
                print(
                    f"  Total Shield Ablated (Return):      {total_shield_lost_return_print:.3e} kg"
                )
                print(
                    f"Final Shield Mass (End):              {m_shield_final_after_return:.3e} kg"
                )  # Prints corrected value
                print(
                    f"Final Mass (End of Return):           {m_final_after_return:.4e} kg (Struct+Payload+Shield+Sail+Mag)"
                )  # Mass from ODE end state

            # --- Total Mission Summary ---
            if (
                INCLUDE_RETURN_TRIP and return_trip_success
            ):  # This now only triggers for Mode 2 success
                mode_str = "Standard"  # Only Mode 2 remains
                if np.isfinite(report_t_total_outbound_sec) and np.isfinite(
                    t_total_return_sec
                ):
                    total_round_trip_time_sec = (
                        report_t_total_outbound_sec + t_total_return_sec
                    )
                    total_mission_time_years = total_round_trip_time_sec / SECS_PER_YEAR
                    return_time_years = t_total_return_sec / SECS_PER_YEAR
                    outbound_time_years_print = (
                        report_t_total_outbound_sec / SECS_PER_YEAR
                    )
                    print(
                        "\n"
                        + "=" * 60
                        + f"\n--- TOTAL ROUND TRIP SUMMARY ({mode_str}) ---\n"
                        + "=" * 60
                    )
                    print(
                        f"Total Mission Time:                    {total_mission_time_years:.4f} years"
                    )
                    print(
                        f"  (Outbound: {outbound_time_years_print:.4f} years, Return: {return_time_years:.4f} years)"
                    )
                    print(
                        f"Final Mass after Return (Ship): {m_final_after_return:.4e} kg"
                    )
                    print(
                        f"Final Shield Mass after Return (Ship): {m_shield_final_after_return:.3e} kg"
                    )  # Prints corrected value
                    print("=" * 60)
                else:
                    print(
                        "\n--- TOTAL ROUND TRIP SUMMARY ---\nCould not calculate total mission time due to invalid leg times."
                    )
            elif (
                INCLUDE_RETURN_TRIP and not return_trip_success
            ):  # Handles Mode 2 failure
                print(
                    "\n--- TOTAL ROUND TRIP SUMMARY ---\nReturn trip calculation failed, total round trip time is not meaningful.\nFailure Reason: {return_error_msg}"
                )

            print("\nGenerating data for plots...")

            # Collect optimal parameters and necessary results
            optimal_params_for_plot = {
                'fuel_total': optimal_m_fuel_total,
                'magsail_mass': effective_m_magsail_report, # Magsail mass used in report
                'brake_fraction': optimal_fuel_brake_fraction
            }

            # Collect calculated results from the main simulation
            # You need to ensure these variables exist and are correct
            # at this point in the code.
            sim_results_for_plot = {
                 'outbound': {
                     't_accel': report_t_accel, 'd_accel': report_d_accel, 'v_max': report_v_max,
                     'm_shield_initial': report_m_shield_initial, 'loss_accel': report_loss_accel,
                     't_coast': report_t_coast, 'd_coast': report_d_coast, 'loss_coast': report_loss_coast,
                     'v_start_brake': v_start_final_brake_report,
                     # These might need explicit calculation/storage before this point if not already available
                     'm_shield_at_brake_start': report_m_shield_at_brake_start if 'report_m_shield_at_brake_start' in locals() else (report_m_shield_initial - report_loss_accel - report_loss_coast),
                     'm_total_at_brake_start': report_m_total_at_brake_start if 'report_m_total_at_brake_start' in locals() else None, # Handle potential missing variable
                     'K_drag_mag_final_brake': report_K_drag_mag_final_brake if 'report_K_drag_mag_final_brake' in locals() else None, # Handle potential missing variable
                     't_brake': report_t_final_brake,
                     'fuel_used_brake': report_fuel_used_brake, # From brake_result_final
                     'loss_brake': report_loss_brake,           # From brake_result_final
                     'm_total_end': report_m_total_end_journey, # From brake_result_final
                     'm_shield_end': report_m_shield_end_journey, # From brake_result_final or corrected
                 },
                 'return_success': False # Default
            }

            # --- Add return data if it exists and was successful ---
            if mission_mode == '2' and 'return_trip_success' in locals() and return_trip_success:
                 # Ensure return variables exist and have correct values
                 # (e.g., t_accel_return, d_accel_return, v_max_return, etc.)
                 # You might need to extract these from a return results dictionary if
                 # you created one, or calculate them here if not explicitly saved before.
                 # THIS PART REQUIRES ADAPTATION BASED ON HOW YOU STORE RETURN RESULTS
                 print("INFO: Preparing return leg data for plot...")
                 try:
                    sim_results_for_plot['return_success'] = True
                    # Ensure all these return variables are defined in your scope before this point
                    sim_results_for_plot['return'] = {
                         't_accel': t_accel_return, 'd_accel': d_accel_return, 'v_max': v_max_return,
                         'm_shield_initial': m_shield_start_return, # Shield at start of return
                         'loss_accel': loss_accel_return,
                         't_coast': t_coast_return, 'd_coast': d_coast_return, 'loss_coast': loss_coast_return,
                         'v_start_brake': v_start_final_brake_return,
                         # You might need to recalculate or store these return brake start masses/K_drag
                         'm_shield_at_brake_start': m_shield_at_coast_start_return - loss_coast_return if 'm_shield_at_coast_start_return' in locals() and 'loss_coast_return' in locals() else None,
                         'm_total_at_brake_start': m_total_at_coast_start_return - loss_coast_return if 'm_total_at_coast_start_return' in locals() and 'loss_coast_return' in locals() else None,
                         'K_drag_mag_final_brake': K_drag_coast_return if 'K_drag_coast_return' in locals() else None, # Or the K specific to return brake start
                         't_brake': t_brake_return,
                         'fuel_used_brake': fuel_used_brake_return,
                         'loss_brake': loss_brake_return,
                         'm_total_end': m_final_after_return,
                         'm_shield_end': m_shield_final_after_return,
                     }
                 except NameError as ne:
                      print(f"WARN: Missing variable for return plot data ({ne}). Return plot might fail or be incomplete.")
                      sim_results_for_plot['return_success'] = False
                 except Exception as e_ret_data:
                      print(f"WARN: Error preparing return plot data ({e_ret_data}). Return plot might fail or be incomplete.")
                      sim_results_for_plot['return_success'] = False


            # Collect necessary constants
            constants_for_plot = {
                'ACCEL': ACCEL, 'V_E': V_E, 'M_BASE': M_BASE,
                'RHO_IMPACTORS': RHO_IMPACTORS, 'A_SHIELD': A_SHIELD,
                'ETA_ABLATIVE': ETA_ABLATIVE, 'MIN_M_SHIELD_REMAINING': MIN_M_SHIELD_REMAINING,
                'SECS_PER_YEAR': SECS_PER_YEAR, 'C_LIGHT': C_LIGHT,
                'D_TRAPPIST': D_TRAPPIST, 'V_F_BRAKING': V_F_BRAKING,
                'MIN_BRAKE_DECEL_EFFECTIVE': MIN_BRAKE_DECEL_EFFECTIVE,
                'RHO_ISM': RHO_ISM, 'B_COIL_MAX': B_COIL_MAX, 'LINEAR_DENSITY': LINEAR_DENSITY,
                'MU_0': MU_0, 'C_D_MAG': C_D_MAG
                # Add more if generate_plot_data needs them
            }

            # Generate data and create plots
            plot_data_results = generate_plot_data(optimal_params_for_plot,
                                                    sim_results_for_plot,
                                                    constants_for_plot,
                                                    use_magsail,
                                                    mission_mode,
                                                    cfg=cfg)

            if plot_data_results:
                print("Creating plots...")
                create_plots(plot_data_results, constants_for_plot, mission_mode)
            else:
                print("Failed to generate data for plots.")

            # --- Cost Estimation (Simplified for Mode 1 & 2 only) ---
            print("\n--- Cost Estimation (Highly Speculative, approx 2025 USD) ---")
            num_ships = 1  # Always 1 ship now
            fuel_mass_factor = 1
            total_mass_to_launch = np.nan
            fuel_note = ""
            if not np.isfinite(report_m_shield_initial):
                print("ERROR: Cannot calculate cost, initial shield mass is invalid.")
            else:
                launch_m_fuel_outbound = optimal_m_fuel_total
                launch_m_fuel_return = optimal_m_fuel_total
                launch_m_shield = report_m_shield_initial
                launch_m_magsail = effective_m_magsail_report
                launch_m_sail = optimal_m_sail_mass
                if IS_ROUND_TRIP_STANDARD:  # Mode 2
                    mass_to_launch_ship1 = (
                        M_BASE
                        + launch_m_shield
                        + launch_m_sail
                        + launch_m_magsail
                        + launch_m_fuel_outbound
                        + launch_m_fuel_return
                    )
                    total_mass_to_launch = mass_to_launch_ship1
                    fuel_mass_factor = 2
                    fuel_note = "(Outbound + Return, 1 Ship)"
                else:  # Mode 1 (IS_ONE_WAY)
                    mass_to_launch_ship1 = (
                        M_BASE
                        + launch_m_shield
                        + launch_m_sail
                        + launch_m_magsail
                        + launch_m_fuel_outbound
                    )
                    total_mass_to_launch = mass_to_launch_ship1
                    fuel_mass_factor = 1
                    fuel_note = "(Outbound Only)"

                cost_fuel_material = (
                    optimal_m_fuel_total * fuel_mass_factor
                ) * COST_PER_KG_FUEL_USD
                payload_mass_total_costed = M_PAYLOAD  # Always 1 payload costed
                cost_payload = payload_mass_total_costed * COST_PER_KG_PAYLOAD_USD
                cost_structure = M_STRUCTURE * COST_PER_KG_STRUCTURE_USD * num_ships
                cost_shield = launch_m_shield * COST_PER_KG_SHIELD_USD * num_ships
                cost_magsail = launch_m_magsail * COST_PER_KG_MAGSAIL_USD * num_ships
                cost_hardware_subtotal = (
                    cost_payload
                    + cost_structure
                    + cost_shield
                    + cost_magsail
                    + cost_fuel_material
                )
                print(
                    f"\nComponent Manufacturing Costs (excluding launch, {num_ships} ship):"
                )
                print(
                    f"  Payload Cost (1 payload total):      ${cost_payload / 1e9:.3f} Billion"
                )
                print(
                    f"  Structure Cost ({num_ships} ship):            ${cost_structure / 1e9:.3f} Billion"
                )
                print(
                    f"  Shield Cost ({num_ships} ship):              ${cost_shield / 1e9:.3f} Billion"
                )
                print(
                    f"  Magsail System Cost ({num_ships} ship):      ${cost_magsail / 1e9:.3f} Billion"
                )
                print(
                    f"  Fuel Material Cost (Total):        ${cost_fuel_material / 1e9:.3f} Billion {fuel_note}"
                )
                print(f"--------------------------------------------------")
                print(
                    f"  Subtotal Hardware Cost:            ${cost_hardware_subtotal / 1e9:.3f} Billion (${cost_hardware_subtotal / 1e12:.4f} Trillion)"
                )
                if np.isnan(total_mass_to_launch):
                    print("\nERROR: Could not determine total mass to launch.")
                    cost_launch = 0
                else:
                    cost_launch = total_mass_to_launch * COST_PER_KG_LAUNCH_USD
                    print(
                        f"\nEstimated Launch Cost (at ${COST_PER_KG_LAUNCH_USD:.0f}/kg):"
                    )
                    print(
                        f"  Total Mass to Launch:              {total_mass_to_launch:.3e} kg"
                    )
                    print(
                        f"  Launch Cost:                       ${cost_launch / 1e9:.3f} Billion (${cost_launch / 1e12:.4f} Trillion)"
                    )
                cost_rd_infra = COST_RD_INFRASTRUCTURE_TRILLIONS_USD * 1e12
                print(
                    f"\nEstimated Fixed R&D + Infrastructure Cost: ${cost_rd_infra / 1e12:.1f} Trillion USD"
                )
                cost_total_mission_no_rd = cost_hardware_subtotal + cost_launch
                cost_total_estimated = cost_total_mission_no_rd + cost_rd_infra
                print(
                    "\n---------------------------------------------------------------------------"
                )
                print(
                    f"ESTIMATED MISSION COST (Hardware + Launch): ~${cost_total_mission_no_rd / 1e9:.3f} Billion USD"
                )
                print(
                    "---------------------------------------------------------------------------"
                )
                print(
                    f"ESTIMATED TOTAL PROGRAM COST (incl. R&D):   ~${cost_total_estimated / 1e12:.1f} Trillion USD"
                )
                print(
                    "---------------------------------------------------------------------------"
                )
                print(
                    "\nFactors NOT explicitly included: Reliability, detailed shield performance vs. dust, "
                )
                print(
                    "  orbital assembly, mission operations, political factors, technology maturation, etc."
                )  # Removed rendezvous complexity

        else:  # valid_outbound_report is False
            print(
                "\n--- Optimal Parameters Found (Detailed Outbound Breakdown Failed) ---"
            )
            print(
                f"Optimization likely found a solution, but detailed recalculation failed."
            )
            print(
                f"Minimum Travel Time Objective Value (from Optimizer): {min_time_objective_val / SECS_PER_YEAR:.4f} years ({min_time_objective_val:.4e} s)"
            )
            print(f"\nOptimal Parameters Found by Optimizer:")
            print(f"  Total Fuel Mass (Outbound Burn):{optimal_m_fuel_total:.3e} kg")
            print(
                f"  Magsail System Mass:          {optimal_m_magsail:.3e} kg {report_note}"
            )
            print(f"  Braking Fuel Fraction:        {optimal_fuel_brake_fraction:.4f}")
            try:
                if "report_m_shield_initial" in locals() and np.isfinite(
                    report_m_shield_initial
                ):
                    print(
                        f"  (Calculated Initial Shield Mass before error: {report_m_shield_initial:.3e} kg)"
                    )
            except NameError:
                pass
            print(
                "\nCould not generate detailed phase breakdown, return trip details, or cost estimate due to recalculation errors."
            )
            print("Check the traceback above for details on the error.")

    else:  # Optimization failed
        print(f"\n--- Optimization Failed ---")
        print(
            f"Global optimization did NOT converge or failed to find a valid solution."
        )
        print(f"Optimizer message: {result_optim.message}")
        fun_val_str = (
            f"{result_optim.fun:.4e}"
            if hasattr(result_optim, "fun") and np.isfinite(result_optim.fun)
            else f"{result_optim.fun}"
        )
        print(f"Final objective function value: {fun_val_str}")
        if hasattr(result_optim, "x") and result_optim.x is not None:
            try:
                last_params = result_optim.x
                print(f"\nLast evaluated parameters (may be invalid):")
                if len(last_params) == num_optim_params:
                    if use_magsail:
                        print(
                            f"  m_fuel = {last_params[0]:.3e}\n  m_magsail = {last_params[1]:.3e}\n  frac_brake = {last_params[2]:.4f}"
                        )
                    else:
                        print(
                            f"  m_fuel = {last_params[0]:.3e}\n  m_magsail = 0.0 (Disabled)\n  frac_brake = {last_params[1]:.4f}"
                        )
                else:
                    print(
                        f"  Params array (unexpected length {len(last_params)}): {last_params}"
                    )
            except (IndexError, TypeError):
                print(f"  Last evaluated parameters array: {result_optim.x}")
        else:
            print("  No information available on the last evaluated parameters.")

    # --- End of Script ---
    total_runtime = time.time() - start_time_main_clock
    print(f"\n--- Total Script Runtime: {total_runtime:.2f} seconds ---")
    print("--- End of Script ---")
