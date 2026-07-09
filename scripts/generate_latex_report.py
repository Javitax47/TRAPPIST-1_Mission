# -*- coding: utf-8 -*-
"""Generate a complete LaTeX report using pylatex."""
import os, pickle, sys
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

import legacy
from pylatex import Document, Section, Subsection, Command, Package
from pylatex.utils import NoEscape

YR = legacy.SECS_PER_YEAR


def E(x, prec=3):
    """Scientific notation for LaTeX (without surrounding $)."""
    if not np.isfinite(x):
        return '---'
    if x == 0:
        return '0'
    s = f'{x:.{prec}e}'
    mantissa, exp = s.split('e')
    exp = int(exp)
    if exp == 0:
        return f'{float(mantissa):.{prec}f}'
    mantissa = mantissa.rstrip('0').rstrip('.') if '.' in mantissa else mantissa
    return mantissa + ' \\times 10^{' + str(exp) + '}'


def yr(s):
    return s / YR


def compute_metrics(cfg, result):
    """Recompute trajectory and cost metrics from a result object."""
    if cfg.use_magsail:
        m_fuel_total = float(result.x[0])
        m_magsail = float(result.x[1])
        fuel_brake_frac = float(result.x[2])
    else:
        m_fuel_total = float(result.x[0])
        m_magsail = 0.0
        fuel_brake_frac = float(result.x[1])

    m_fuel_brake = m_fuel_total * fuel_brake_frac
    m_fuel_accel = m_fuel_total - m_fuel_brake

    v_max_init = legacy.solve_v_max(m_fuel_accel, 0.0, 0.0, legacy.M_BASE, 0.0, legacy.V_E)
    avg_v = v_max_init / 2.0
    t_coarse = legacy.D_TRAPPIST / max(avg_v, 1.0)
    power_coarse = 0.5 * legacy.RHO_IMPACTORS * legacy.A_SHIELD * avg_v**3
    E_out = power_coarse * t_coarse
    m_shield_initial = (E_out / legacy.ETA_ABLATIVE) * cfg.shield_factor
    m_shield_initial = max(1.0, min(m_shield_initial, legacy.MAX_M_SHIELD))

    v_max = legacy.solve_v_max(m_fuel_accel, 0.0, 0.0, legacy.M_BASE, m_shield_initial, legacy.V_E)

    t_accel = v_max / legacy.ACCEL
    d_accel = 0.5 * legacy.ACCEL * t_accel**2
    loss_accel = (0.125 * legacy.RHO_IMPACTORS * legacy.A_SHIELD
                  / (legacy.ETA_ABLATIVE * legacy.ACCEL)) * v_max**4
    loss_accel = max(0.0, min(loss_accel, m_shield_initial - 1.0))

    extra = m_fuel_total if cfg.mission_mode == '2' else 0.0
    m_shield_after_accel = max(1.0, m_shield_initial - loss_accel)

    t_coast = (legacy.D_TRAPPIST - d_accel) / v_max if v_max > 0 else 0
    d_coast = legacy.D_TRAPPIST - d_accel
    loss_coast = 0.0
    if t_coast > 0 and legacy.ETA_ABLATIVE > 1e-9 and v_max > 1.0:
        power_coast = 0.5 * legacy.RHO_IMPACTORS * legacy.A_SHIELD * v_max**3
        loss_coast = min((power_coast / legacy.ETA_ABLATIVE) * t_coast, m_shield_after_accel - 1.0)
        loss_coast = max(0.0, loss_coast)

    t_brake = v_max / legacy.ACCEL
    d_brake = 0.5 * legacy.ACCEL * t_brake**2
    loss_brake = 0.0

    total_shield_lost = loss_accel + loss_coast + loss_brake
    final_shield = max(legacy.MIN_M_SHIELD_REMAINING, m_shield_initial - total_shield_lost)

    cost_structure = legacy.M_STRUCTURE * legacy.COST_PER_KG_STRUCTURE_USD
    cost_payload = legacy.M_PAYLOAD * legacy.COST_PER_KG_PAYLOAD_USD
    cost_shield = m_shield_initial * legacy.COST_PER_KG_SHIELD_USD
    cost_magsail = m_magsail * legacy.COST_PER_KG_MAGSAIL_USD
    fuel_factor = 2 if cfg.mission_mode == '2' else 1
    cost_fuel = m_fuel_total * fuel_factor * legacy.COST_PER_KG_FUEL_USD
    hw_subtotal = cost_payload + cost_structure + cost_shield + cost_magsail + cost_fuel
    launch_mass = legacy.M_BASE + m_shield_initial + m_magsail + m_fuel_total * fuel_factor
    cost_launch = launch_mass * legacy.COST_PER_KG_LAUNCH_USD
    total_no_rd = hw_subtotal + cost_launch
    total_with_rd = total_no_rd + legacy.COST_RD_INFRASTRUCTURE_TRILLIONS_USD * 1e12

    return dict(
        m_fuel_total=m_fuel_total, m_magsail=m_magsail,
        fuel_brake_frac=fuel_brake_frac, m_shield_initial=m_shield_initial,
        E_out=E_out, v_max=v_max,
        t_accel=t_accel, d_accel=d_accel, loss_accel=loss_accel,
        t_coast=t_coast, d_coast=d_coast, loss_coast=loss_coast,
        t_brake=t_brake, d_brake=d_brake, loss_brake=loss_brake,
        total_shield_lost=total_shield_lost, final_shield=final_shield,
        cost_payload=cost_payload, cost_structure=cost_structure,
        cost_shield=cost_shield, cost_magsail=cost_magsail,
        cost_fuel=cost_fuel, hw_subtotal=hw_subtotal,
        cost_launch=cost_launch, total_no_rd=total_no_rd,
        total_with_rd=total_with_rd,
    )


def main():
    pkl_path = os.path.join(project_root, 'detailed_report_data.pkl')
    with open(pkl_path, 'rb') as f:
        reports = pickle.load(f)

    doc = Document('LegacyResults', documentclass='article',
                   document_options=['11pt', 'a4paper'],
                   geometry_options=dict(margin='2.5cm'))

    for pkg in ['inputenc', 'fontenc', 'amsmath', 'amssymb', 'amsfonts',
                'booktabs', 'longtable', 'graphicx', 'xcolor', 'array',
                'caption', 'hyperref']:
        opts = ['utf8'] if pkg == 'inputenc' else (['T1'] if pkg == 'fontenc' else None)
        doc.packages.append(Package(pkg, options=opts))

    doc.preamble.append(Command('title', NoEscape(
        r'\textbf{Interstellar Travel Simulation to TRAPPIST-1}\\'
        r'\large Optimal Mission Profiles for Project Helios')))
    doc.preamble.append(Command('author', 'THRIVE'))
    doc.preamble.append(Command('date', NoEscape(r'\today')))

    doc.append(NoEscape(r'\maketitle'))
    doc.append(NoEscape(r'\begin{abstract}'))
    doc.append('We numerically optimise three interstellar mission profiles to the')
    doc.append('ultracool dwarf TRAPPIST-1 (39.6 ly): one-way with magsail braking,')
    doc.append('one-way without magsail, and crewed round-trip. Optimal vehicle')
    doc.append('parameters, trajectory phases and speculative cost estimates reported.')
    doc.append(NoEscape(r'\end{abstract}'))

    # Physical Model
    with doc.create(Section('Physical Model')):
        with doc.create(Subsection('Target and Medium')):
            doc.append(NoEscape(r'\begin{itemize}'))
            doc.append(NoEscape(r'  \item \textbf{Distance:} $D \approx ' + E(legacy.D_TRAPPIST) + r'~m $\approx ' + f'{legacy.D_TRAPPIST/(legacy.C_LIGHT*YR):.1f}' + r'~ly$'))
            doc.append(NoEscape(r'  \item \textbf{ISM density:} $\rho_{\mathrm{ISM}} = ' + E(legacy.RHO_ISM) + r'~kg/m^3$'))
            doc.append(NoEscape(r'  \item \textbf{Exhaust velocity:} $v_e = ' + E(legacy.V_E) + r'~m/s$'))
            doc.append(NoEscape(r'  \item \textbf{Acceleration:} $a = ' + f'{legacy.ACCEL:.4f}' + r'~m/s^2$'))
            doc.append(NoEscape(r'  \item \textbf{Shield area:} $A_{\mathrm{shield}} \approx ' + f'{legacy.A_SHIELD:.0f}' + r'~m^2$'))
            doc.append(NoEscape(r'  \item \textbf{Ablation energy:} $\eta = ' + E(legacy.ETA_ABLATIVE) + r'~J/kg$'))
            doc.append(NoEscape(r'  \item \textbf{Magsail field:} $B_{\max} = ' + f'{legacy.B_COIL_MAX:.0f}' + r'~T$'))
            doc.append(NoEscape(r'  \item \textbf{Arrival velocity:} $v_f = ' + f'{legacy.V_F_BRAKING:.0f}' + r'~m/s$'))
            doc.append(NoEscape(r'\end{itemize}'))

        with doc.create(Subsection('Magnetic Sail')):
            doc.append('When enabled, a superconducting loop generates an effective cross-section.')
            doc.append(NoEscape(r'Drag: $a_{\mathrm{drag}} = K v^2 / M$ with $K = \tfrac{1}{2} C_D A_{\mathrm{eff}} \rho_{\mathrm{ISM}}$.'))

    with doc.create(Section('Optimisation')):
        doc.append('The objective is total mission time. Decision variables: fuel mass,')
        doc.append('magsail wire mass (if enabled), and braking fraction.')
        doc.append(NoEscape(r'Global search uses \texttt{scipy.differential\_evolution} (maxiter=60, popsize=15).'))

    # Per-scenario
    labels = {
        'one_way_magsail': 'One-Way + Magsail',
        'one_way_no_magsail': 'One-Way, No Magsail',
        'round_trip_magsail': 'Round-Trip + Magsail',
    }
    cost_notes = {
        'one_way_magsail': '(Outbound Only)',
        'one_way_no_magsail': '(Outbound Only)',
        'round_trip_magsail': '(Outbound + Return)',
    }

    for r in reports:
        name = r['name']
        label = labels.get(name, name)
        note = cost_notes.get(name, '')
        cfg = r['cfg']
        result = r['result']
        m = compute_metrics(cfg, result)

        obj_yr = yr(result.fun)
        v_pct = m['v_max'] / legacy.C_LIGHT * 100
        abl_pct = (m['total_shield_lost'] / m['m_shield_initial'] * 100
                   if m['m_shield_initial'] > 0 else 0)

        with doc.create(Section(label)):
            doc.append(NoEscape(r'\begin{itemize}'))
            doc.append(NoEscape(r'  \item \textbf{Objective:} $' + E(result.fun) + r'~s$ = ' + f'{obj_yr:.2f}' + r'~yr'))
            doc.append(NoEscape(r'  \item \textbf{Max velocity:} $' + E(m['v_max']) + r'~m/s$ = ' + f'{v_pct:.2f}' + r'\% $c$'))
            doc.append(NoEscape(r'  \item \textbf{Fuel:} $' + E(m['m_fuel_total']) + r'~kg$ (' + f'{m["m_fuel_total"]/1e6:.0f}' + r'~kt)'))
            doc.append(NoEscape(r'  \item \textbf{Braking fraction:} $f_{\mathrm{brake}} = ' + f'{m["fuel_brake_frac"]:.4f}' + '$'))
            if cfg.use_magsail:
                doc.append(NoEscape(r'  \item \textbf{Magsail mass:} $' + E(m['m_magsail']) + r'~kg$ (' + f'{m["m_magsail"]/1e3:.0f}' + r'~t)'))
            doc.append(NoEscape(r'  \item \textbf{Shield (initial):} $' + E(m['m_shield_initial']) + r'~kg$ (' + f'{m["m_shield_initial"]/1e6:.0f}' + r'~kt)'))
            doc.append(NoEscape(r'  \item \textbf{Received energy:} $' + E(m['E_out']) + r'~J$'))
            doc.append(NoEscape(r'\end{itemize}'))

            doc.append(NoEscape(r'\begin{itemize}'))
            doc.append(NoEscape(r'  \item \textbf{Acceleration} (' + f'{yr(m["t_accel"]):.2f}' + r'~yr): $d =' + E(m['d_accel']) + r'~m$, $\Delta M_{\mathrm{shield}} =' + E(m['loss_accel']) + r'~kg$'))
            doc.append(NoEscape(r'  \item \textbf{Coast} (' + f'{yr(m["t_coast"]):.2f}' + r'~yr): $d =' + E(m['d_coast']) + r'~m$, $\Delta M_{\mathrm{shield}} =' + E(m['loss_coast']) + r'~kg$'))
            doc.append(NoEscape(r'  \item \textbf{Braking} (' + f'{yr(m["t_brake"]):.2f}' + r'~yr): $d =' + E(m['d_brake']) + r'~m$, $\Delta M_{\mathrm{shield}} =' + E(m['loss_brake']) + r'~kg$'))
            doc.append(NoEscape(r'\end{itemize}'))

            d_sum = m['d_accel'] + m['d_coast'] + m['d_brake']
            d_err = (d_sum - legacy.D_TRAPPIST) / legacy.D_TRAPPIST * 100
            doc.append(NoEscape(r'\noindent \textbf{Final shield:} $' + E(m['final_shield']) + r'~kg$ (ablated ' + f'{abl_pct:.1f}' + r'\%).'))
            doc.append(NoEscape(r'\textit{Distance check:} error ' + f'{d_err:.3f}' + r'\%.'))

            doc.append(NoEscape(r'\begin{itemize}'))
            doc.append(NoEscape(r'  \item \textbf{Payload:} \$' + f'{m["cost_payload"]/1e9:,.0f}' + ' B'))
            doc.append(NoEscape(r'  \item \textbf{Structure:} \$' + f'{m["cost_structure"]/1e9:,.0f}' + ' B'))
            doc.append(NoEscape(r'  \item \textbf{Shield:} \$' + f'{m["cost_shield"]/1e9:,.0f}' + ' B'))
            if cfg.use_magsail:
                doc.append(NoEscape(r'  \item \textbf{Magsail:} \$' + f'{m["cost_magsail"]/1e9:,.0f}' + ' B'))
            doc.append(NoEscape(r'  \item \textbf{Fuel ' + note + ':} \$' + f'{m["cost_fuel"]/1e9:,.0f}' + ' B'))
            doc.append(NoEscape(r'  \item \textbf{Launch:} \$' + f'{m["cost_launch"]/1e9:,.0f}' + ' B'))
            doc.append(NoEscape(r'  \addlinespace'))
            doc.append(NoEscape(r'  \item \textbf{HW + Launch (optimizable):} $\mathbf{' + f'{m["total_no_rd"]/1e9:,.0f}' + '}$~B'))
            doc.append(NoEscape(r'  \item \textbf{R\&D + Infrastructure (fixed):} \$20.0~T'))
            doc.append(NoEscape(r'  \addlinespace'))
            doc.append(NoEscape(r'  \item \textbf{Grand total:} $\mathbf{' + f'{m["total_with_rd"]/1e12:,.2f}' + '}$~T'))
            doc.append(NoEscape(r'\end{itemize}'))

    with doc.create(Section('Comparison')):
        doc.append(NoEscape(r'\begin{itemize}'))
        doc.append(NoEscape(r'\item One-way profiles converge to $\sim$18--$19\,\%\,c$ with $\sim$990 kt fuel.'))
        doc.append(NoEscape(r'\item Round-trip penalty: $\sim$1.6\,\%\,c$, $\sim$2\,472 yr outbound.'))
        doc.append(NoEscape(r'\item Shield erosion below 1\,\% in all scenarios.'))
        doc.append(NoEscape(r'\item Costs dominated by fuel + launch ($\sim$\$500 B each).'))
        doc.append(NoEscape(r'\end{itemize}'))

    with doc.create(Section('Caveats and Extensions')):
        doc.append(NoEscape(r'\begin{enumerate}'))
        doc.append(NoEscape(r'\item \textbf{Newtonian physics by default.} Enable \texttt{use\_relativistic=True} in \texttt{MissionConfig} to use the Marscher relativistic rocket equation. At 18\,\%\,$c$ the $\Delta v$ error is $\sim$2\,\%.'))
        doc.append(NoEscape(r'\item \textbf{Constant ISM density by default.} Enable \texttt{use\_ism\_profile=True} for a 3-zone model (Local Bubble / Local Cloud / surrounding ISM).'))
        doc.append(NoEscape(r'\item \textbf{No sensitivity analysis by default.} Use \texttt{physics\_extensions.sensitivity\_report()} for one-at-a-time or Monte-Carlo robustness checks.'))
        doc.append(NoEscape(r'\item \textbf{Arrival velocity $v_f = 500$~m/s is a bookkeeping target, not orbital.} Enable \texttt{include\_orbital\_insertion=True} to report the TRAPPIST-1e capture $\Delta v$ ($\sim$11.5 km/s).'))
        doc.append(NoEscape(r'\item \textbf{Cost model is deliberately naive} -- flat \$500/kg launch, no learning curve, no in-orbit assembly. Figures are order-of-magnitude calibrations only.'))
        doc.append(NoEscape(r'\end{enumerate}'))

    doc.generate_tex(os.path.join(project_root, 'LegacyResults'))
    print(f'Wrote {os.path.join(project_root, "LegacyResults.tex")}')


if __name__ == '__main__':
    main()
