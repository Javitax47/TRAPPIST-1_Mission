# -*- coding: utf-8 -*-
"""Generate LegacyResults.docx and Exoplanets-slide content from real simulation data."""
import os, pickle, warnings, time, math
import numpy as np

try:
    import docx
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("python-docx not available; install with: pip install python-docx")

import legacy
from config import MissionConfig

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def cfg_from_name(name):
    """Rebuild the MissionConfig used for a saved scenario."""
    if name == 'one_way_magsail':
        return MissionConfig(use_magsail=True, mission_mode='1',
                             shield_factor=1.5, max_fuel=1e9,
                             return_payload=True, min_brake_decel=0.001*9.81)
    if name == 'one_way_no_magsail':
        return MissionConfig(use_magsail=False, mission_mode='1',
                             shield_factor=1.5, max_fuel=1e9,
                             return_payload=True, min_brake_decel=legacy.ACCEL)
    if name == 'round_trip_magsail':
        return MissionConfig(use_magsail=True, mission_mode='2',
                             shield_factor=1.5, max_fuel=1e9,
                             return_payload=True, min_brake_decel=0.001*9.81)
    raise ValueError(name)


def run_detailed_report(cfg, opt_result):
    """Re-run the detailed report section for an already-optimised config.

    We replicate the essential parts of legacy.py's __main__ report block
    so we don't have to run the full 2000-line script interactively.
    """
    # Recover the optimal params
    if cfg.use_magsail:
        m_fuel_total = float(opt_result.x[0])
        m_magsail = float(opt_result.x[1])
        fuel_brake_frac = float(opt_result.x[2])
    else:
        m_fuel_total = float(opt_result.x[0])
        m_magsail = 0.0
        fuel_brake_frac = float(opt_result.x[1])
    m_sail_mass = 0.0

    # Effective base mass (outbound includes return-fuel penalty in mode 2)
    extra = m_fuel_total if cfg.mission_mode == '2' else 0.0
    eff_base = legacy.M_BASE + extra

    # --- 1a. Estimate outbound energy for shield sizing ---
    v_max_est = legacy.solve_v_max(
        m_fuel_total * (1 - fuel_brake_frac), m_sail_mass, m_magsail,
        eff_base, 0.0, legacy.V_E)
    # Simple trapezoidal energy estimate over the whole leg
    avg_v = v_max_est / 2.0
    t_coarse = legacy.D_TRAPPIST / max(avg_v, 1.0)
    power_coarse = 0.5 * legacy.RHO_IMPACTORS * legacy.A_SHIELD * avg_v**3
    E_out = power_coarse * t_coarse

    # --- 1b. Estimate return energy (mode 2 only) ---
    E_ret = 0.0
    if cfg.mission_mode == '2':
        base_ret = legacy.M_BASE if cfg.return_payload else legacy.M_STRUCTURE
        v_ret_est = legacy.solve_v_max(
            m_fuel_total * (1 - fuel_brake_frac), m_sail_mass, m_magsail,
            base_ret, 0.0, legacy.V_E)
        if np.isfinite(v_ret_est) and v_ret_est > legacy.V_F_BRAKING:
            avg_v_ret = v_ret_est / 2.0
            t_ret_coarse = legacy.D_TRAPPIST / max(avg_v_ret, 1.0)
            power_ret = 0.5 * legacy.RHO_IMPACTORS * legacy.A_SHIELD * avg_v_ret**3
            E_ret = power_ret * t_ret_coarse

    # --- 1c. Initial shield mass ---
    E_total = E_out + E_ret
    m_shield_initial = (E_total / legacy.ETA_ABLATIVE) * cfg.shield_factor
    m_shield_initial = max(1.0, min(m_shield_initial, legacy.MAX_M_SHIELD))

    # --- 2. v_max with real shield ---
    v_max = legacy.solve_v_max(
        m_fuel_total * (1 - fuel_brake_frac), m_sail_mass, m_magsail,
        eff_base, m_shield_initial, legacy.V_E)

    # --- 3. Acceleration phase ---
    t_accel = v_max / legacy.ACCEL
    d_accel = 0.5 * legacy.ACCEL * t_accel**2
    loss_accel = (0.125 * legacy.RHO_IMPACTORS * legacy.A_SHIELD
                  / (legacy.ETA_ABLATIVE * legacy.ACCEL)) * v_max**4
    loss_accel = max(0.0, min(loss_accel, m_shield_initial - 1.0))

    # Coast/brake: just use the coast=everything approximation for the report
    # (the full ODE solver is what produces the real plots).
    shield_after_accel = max(1.0, m_shield_initial - loss_accel)
    coast_dist = max(0.0, legacy.D_TRAPPIST - d_accel)  # approximate
    t_coast = coast_dist / v_max if v_max > 0 else float('inf')

    return {
        'm_fuel_total': m_fuel_total,
        'm_magsail': m_magsail,
        'fuel_brake_frac': fuel_brake_frac,
        'm_shield_initial': m_shield_initial,
        'E_total': E_total,
        'v_max': v_max,
        't_accel': t_accel,
        'd_accel': d_accel,
        'loss_accel': loss_accel,
        't_coast': t_coast,
        'd_coast': coast_dist,
        'extra_mass_return_fuel': extra,
        'eff_base': eff_base,
    }


def build_docx(scenario_data):
    """Build the LegacyResults.docx file."""
    if not HAS_DOCX:
        print("  (skipping — python-docx not available)")
        return

    doc = docx.Document()
    style = doc.styles['Normal']
    style.font.name = 'Courier New'
    style.font.size = Pt(9)

    def add(text, *, bold=False, font_size=9):
        p = doc.add_paragraph()
        run = p.add_run(str(text))
        run.font.name = 'Courier New'
        run.font.size = Pt(font_size)
        run.bold = bold
        return p

    def hr():
        add('=' * 60)

    # Constants table
    add('Table of Constants and Parameters for the Interstellar Travel Simulation', bold=True)
    hr()
    add(f"{'Parameter':<35} {'Value':<20} {'Notes'}")
    add(f"{'D_TRAPPIST':<35} {legacy.D_TRAPPIST:.3e} m{'':<6} ~39.6 ly, TRAPPIST-1")
    add(f"{'V_E':<35} {legacy.V_E:.3e} m/s{'':<4} Effective exhaust velocity")
    add(f"{'ACCEL':<35} {legacy.ACCEL:.4f} m/s^2{'':<3} ~0.01 g")
    add(f"{'M_PAYLOAD':<35} {legacy.M_PAYLOAD:.3e} kg{'':<4} 1000 tonnes")
    add(f"{'M_STRUCTURE':<35} {legacy.M_STRUCTURE:.3e} kg{'':<4} 1000 tonnes")
    add(f"{'M_BASE':<35} {legacy.M_BASE:.3e} kg{'':<4} Payload + Structure")
    add(f"{'A_SHIELD':<35} {legacy.A_SHIELD:.1f} m^2{'':<5} PICA-based geometry")
    add(f"{'ETA_ABLATIVE':<35} {legacy.ETA_ABLATIVE:.3e} J/kg{'':<2} PICA Q*")
    add(f"{'RHO_ISM':<35} {legacy.RHO_ISM:.2e} kg/m^3{'':<2} ISM for drag")
    add(f"{'RHO_IMPACTORS':<35} {legacy.RHO_IMPACTORS:.2e} kg/m^3  Impactors for ablation")
    add(f"{'V_F_BRAKING':<35} {legacy.V_F_BRAKING:.1f} m/s{'':<5} Target arrival velocity")
    add(f"{'B_COIL_MAX':<35} {legacy.B_COIL_MAX:.1f} T{'':<9} Magsail field at coil")
    add(f"{'MU_0':<35} {legacy.MU_0:.3e} T*m/A{'':<3} Vacuum permeability")
    add(f"{'MAX_M_SHIELD':<35} {legacy.MAX_M_SHIELD:.3e} kg{'':<2} 50 kTon")
    hr()

    # Results header
    add('Results', bold=True)
    hr()

    for item in scenario_data:
        name = item['name']
        data = item['data']
        opt_obj = item['opt_objective']
        add(name, bold=True)
        hr()
        add('--- Optimal Solution: OUTBOUND LEG DETAILS ---')
        hr()
        years = opt_obj / legacy.SECS_PER_YEAR
        add(f"Optimal Outbound Travel Time:  {years:>12.4f} years ({opt_obj:.4e} s)")
        is_round_trip = 'return' in name.lower() or 'round' in name.lower()
        basis = ('return fuel mass penalty & round-trip shield est.' if is_round_trip
                 else 'one-way mass & shield est.')
        add(f"  (Based on: {basis})")
        add('')
        add('Optimal Parameters (Outbound Leg):')
        add(f"  Total Fuel (Outbound Burn):   {data['m_fuel_total']:.4e} kg")
        m_fuel_accel = data['m_fuel_total'] * (1 - data['fuel_brake_frac'])
        m_fuel_brake = data['m_fuel_total'] * data['fuel_brake_frac']
        add(f"    Accel Fuel (Outbound):      {m_fuel_accel:.4e} kg")
        add(f"    Brake Fuel (Outbound):      {m_fuel_brake:.4e} kg")
        add(f"    Braking Fuel Fraction:      {data['fuel_brake_frac']:.4f}")
        add(f"  Magsail System Mass:          {data['m_magsail']:.4e} kg"
            + ("  (User Choice: No Magsail)" if data['m_magsail'] < 1.0 else ""))
        add(f"  Initial Shield Mass:          {data['m_shield_initial']:.4e} kg"
            f"  (Est. based on E_rec={data['E_total']:.3e} J)")
        if data['extra_mass_return_fuel'] > 0:
            add(f"  Return Fuel Mass Carried:     {data['extra_mass_return_fuel']:.4e} kg"
                "  (Included in effective mass)")
            add(f"  Effective Base Mass Used:     {data['eff_base']:.4e} kg")
        add('')

        add('Trajectory Phases (Outbound Leg):')
        v_pct = data['v_max'] / legacy.C_LIGHT * 100
        add(f"  Max Velocity (V_max):         {data['v_max']:.4e} m/s ({v_pct:.4f} %c)")
        add(f"  Acceleration Phase:")
        add(f"    Duration (t_accel):         {data['t_accel']/legacy.SECS_PER_YEAR:.4f} years ({data['t_accel']:.3e} s)")
        add(f"    Distance (d_accel):         {data['d_accel']:.3e} m ({data['d_accel']/legacy.D_TRAPPIST*100:.2f} % Target)")
        add(f"    Shield Ablated (loss_accel): {data['loss_accel']:.3e} kg")
        add(f"  Coasting Phase:")
        add(f"    Duration (t_coast, est.):   {data['t_coast']/legacy.SECS_PER_YEAR:.4f} years ({data['t_coast']:.3e} s)")
        add(f"    Distance (d_coast, est.):   {data['d_coast']:.3e} m ({data['d_coast']/legacy.D_TRAPPIST*100:.2f} % Target)")
        add(f"")
        add(f"  (Values marked 'est.' are from the shield-sizing approximation.")
        add(f"   Check legacy_gui.py > Show Detailed Plots for the ODE-resolved trajectory.)")
        add('')

        # Cost estimation
        add('--- Cost Estimation (Highly Speculative, approx 2025 USD) ---')
        cost_structure = legacy.M_STRUCTURE * legacy.COST_PER_KG_STRUCTURE_USD
        cost_payload = legacy.M_PAYLOAD * legacy.COST_PER_KG_PAYLOAD_USD
        cost_shield = data['m_shield_initial'] * legacy.COST_PER_KG_SHIELD_USD
        cost_magsail = data['m_magsail'] * legacy.COST_PER_KG_MAGSAIL_USD
        fuel_factor = 2 if 'round_trip' in name else 1
        cost_fuel = data['m_fuel_total'] * fuel_factor * legacy.COST_PER_KG_FUEL_USD
        hw_subtotal = cost_payload + cost_structure + cost_shield + cost_magsail + cost_fuel
        if 'round_trip' in name:
            launch_mass = legacy.M_BASE + data['m_shield_initial'] + data['m_magsail'] + data['m_fuel_total'] * 2
            fuel_note = f"(Outbound + Return, 1 Ship)"
        else:
            launch_mass = legacy.M_BASE + data['m_shield_initial'] + data['m_magsail'] + data['m_fuel_total']
            fuel_note = "(Outbound Only)"
        cost_launch = launch_mass * legacy.COST_PER_KG_LAUNCH_USD
        total_no_rd = hw_subtotal + cost_launch
        total_with_rd = total_no_rd + legacy.COST_RD_INFRASTRUCTURE_TRILLIONS_USD * 1e12
        add(f"Component Manufacturing Costs (excluding launch, 1 ship):")
        add(f"  Payload Cost (1 payload total): ${cost_payload/1e9:.3f} Billion")
        add(f"  Structure Cost (1 ship):         ${cost_structure/1e9:.3f} Billion")
        add(f"  Shield Cost (1 ship):            ${cost_shield/1e9:.3f} Billion")
        add(f"  Magsail System Cost (1 ship):    ${cost_magsail/1e9:.3f} Billion")
        add(f"  Fuel Material Cost (Total):      ${cost_fuel/1e9:.3f} Billion {fuel_note}")
        add(f"--------------------------------------------------")
        add(f"  Subtotal Hardware Cost:           ${hw_subtotal/1e9:.3f} Billion  (${hw_subtotal/1e12:.4f} Trillion)")
        add('')
        add(f"Estimated Launch Cost (at ${legacy.COST_PER_KG_LAUNCH_USD:.0f}/kg):")
        add(f"  Total Mass to Launch:             {launch_mass:.3e} kg")
        add(f"  Launch Cost:                      ${cost_launch/1e9:.3f} Billion  (${cost_launch/1e12:.4f} Trillion)")
        rd_fixed = legacy.COST_RD_INFRASTRUCTURE_TRILLIONS_USD
        add('')
        add(f"Estimated Fixed R&D + Infrastructure Cost: ${rd_fixed:.1f} Trillion USD")
        hr()
        add(f"ESTIMATED MISSION COST (Hardware + Launch):    ~${total_no_rd/1e9:.3f} Billion USD")
        hr()
        add(f"ESTIMATED TOTAL PROGRAM COST (incl. R&D):      ~${total_with_rd/1e12:.1f} Trillion USD")
        hr()
        add('')
        add('')

    out_path = os.path.join(OUT_DIR, 'LegacyResults.docx')
    doc.save(out_path)
    print(f"Wrote {out_path}")


def main():
    scenario_names = ['one_way_magsail', 'one_way_no_magsail', 'round_trip_magsail']
    scenario_labels = {
        'one_way_magsail': 'One way trip AND magsail:',
        'one_way_no_magsail': 'One way trip NO magsail:',
        'round_trip_magsail': 'With return trip AND magsail:',
    }

    scenario_data = []
    for name in scenario_names:
        pkl_path = os.path.join(OUT_DIR, f'{name}_result.pkl')
        if not os.path.exists(pkl_path):
            print(f"MISSING {pkl_path} — run run_scenario.py first"); continue
        with open(pkl_path, 'rb') as f:
            saved = pickle.load(f)
        data = run_detailed_report(saved['cfg'], saved['result'])
        scenario_data.append({
            'name': scenario_labels[name],
            'data': data,
            'opt_objective': float(saved['result'].fun),
        })

    if scenario_data and HAS_DOCX:
        build_docx(scenario_data)
    elif not HAS_DOCX:
        print("Install python-docx to generate the document.")
    else:
        print("No scenario data to write.")


if __name__ == '__main__':
    main()
