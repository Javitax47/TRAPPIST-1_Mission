# Legacy — Interstellar Travel Simulation to TRAPPIST-1

A numerical optimiser for a crewed (or cargo-only) interstellar mission to the
TRAPPIST-1 system, comparing conventional rocket propulsion against a hybrid
concept that adds a magnetic sail (magsail) for braking assistance.

The core question it tries to answer: *given a fixed payload budget and
physically plausible (if speculative) figures for the engine and shielding,
what is the minimum one-way or round-trip travel time, and what does the
optimal vehicle look like?*

---

## What it does

1. **Models the physics** — Tsiolkovsky Δv, PICA-style ablative shielding,
   ISM drag, magsail braking, propulsive deceleration. The trajectory is
   split into three phases (accelerate, coast, brake) and the coast/brake
   split is found by root-finding so that the total path length matches the
   target distance exactly.

2. **Optimises the design** — Differential evolution searches over the fuel
   load, magsail sail mass (if enabled), and the braking fuel fraction.
   The objective is total mission time subject to the constraint that the
   ship actually reaches the target.

3. **Estimates programme cost** — A rough back-of-the-envelope cost model
   that is deliberately transparent about how speculative it is.

4. **Shows results two ways** — a CLI that runs in a terminal, and a Tkinter
   GUI with real-time animation, cost display, play/pause/reset controls, and
   Matplotlib figures. Both share the same simulation code and produce the
   same numbers.

---

## Quick start

```bash
python -m pip install numpy scipy matplotlib
python legacy.py          # CLI version
python legacy_gui.py      # GUI version
python test_regression.py # sanity-check the physics
```

The CLI prompts interactively for mission type, magsail usage, fuel limit,
shield safety factor, and (for round trips) whether the payload returns or
only the structure does. The GUI exposes the same choices in the left
configuration panel and adds:
- **Real-time cost display** — running estimate of hardware+launch and total programme cost
- **Animation controls** — Play/Pause toggle and Reset button
- **Speed slider** — adjust animation speed from 10ms to 200ms per frame

<p align="center">
  <img src="pictures/legacy_run.gif" width="600" alt="CLI run demo">
  <br><sub><em>CLI walkthrough — mission prompts through to the final result.</em></sub>
</p>

---

## Project layout

```
.
├── legacy.py              # Core physics, ODE solver, optimiser, CLI entry point
├── legacy_gui.py          # Tkinter interface, threading, animation
├── config.py              # Shared constants, ODE tolerances, MissionConfig
├── physics_extensions.py   # Optional: relativistic, ISM profile, sensitivity
├── test_regression.py     # Regression tests
├── scripts/
│   ├── run_scenario.py    # Run one scenario, save result as pickle
│   ├── run_all_scenarios.py  # Run all three scenarios + detailed report
│   ├── generate_report.py    # Build LegacyResults.docx from pickles
│   └── generate_latex_report.py  # Build LegacyResults.tex from pickles
├── LegacyResults.tex      # Full LaTeX report (source)
├── LegacyResults.pdf      # Compiled report
├── LegacyResults.docx     # Word version (kept for compatibility)
├── Exoplanets.pptx        # Supporting presentation
└── README.md
```

<p align="center">
  <img src="pictures/spacecraft_slide.png" width="600" alt="Spacecraft concept slide">
  <br><sub><em>Spacecraft concept slide, from <code>Exoplanets.pptx</code>.</em></sub>
</p>

---

## Architecture

```mermaid
flowchart TD
    GUI["legacy_gui.py"] --> CFG
    CFG["config.py<br/>MissionConfig (frozen)<br/>constants: MAXITER, POPSIZE, RTOL_ODE …"] --> CORE

    subgraph CORE["legacy.py"]
        direction TB
        OBJ["calculate_total_time(cfg) — objective function"] --> VMAX["solve_v_max — Tsiolkovsky"]
        OBJ --> AREA["calculate_magsail_area"]
        OBJ --> SPLIT["find_coast_brake_split — brentq root finding"]
        SPLIT --> BRAKE["calculate_final_braking_phase"]
        BRAKE --> ODE["solve_ivp(ode_system_ablation) — LSODA"]
        PLOT["generate_plot_data — re-integrates ODEs for series"]
        PLOTS["create_plots — Matplotlib figures"]
        MAIN["__main__ — CLI interactive entry point"]
    end
```

`MissionConfig` is a frozen dataclass threaded through the call graph so that
the GUI and the CLI share one code path and produce identical numbers.

---

## Key physical parameters

| Parameter | Value | Notes |
|:---|:---|:---|
| Target distance (D_TRAPPIST) | 3.749 × 10^17 m (~39.6 ly) | TRAPPIST-1 |
| Exhaust velocity (V_E) | 1.2 × 10^7 m/s | Speculative fusion/antimatter |
| Propulsive acceleration | 0.098 m/s² (~0.01 g) | |
| Payload mass | 1 000 t | |
| Structure mass | 1 000 t | |
| Shield area | ~25 850 m² | PICA-based, cylindrical + ring + 3 arms |
| Ablation energy (Q*) | 30 MJ/kg | |
| ISM density (drag) | 1.6 × 10^-22 kg/m³ | |
| Impactor density (ablation) | 1.2 × 10^-23 kg/m³ | |
| Magsail max field | 15 T | At the coil |
| Target arrival speed | 500 m/s | |

---

## Results at a glance

| Scenario | Travel Time | v_max | Fuel | Magsail |
|:---|:---|:---|:---|:---|
| One-way + magsail | 281.6 yr | 18.6 %c | 998 kt | 521 t |
| One-way, no magsail | 289.5 yr | 18.1 %c | 998 kt | — |
| Round-trip + magsail | 2 472 yr (outbound) | 1.63 %c | 931 kt | 421 t |

The round-trip is dramatically slower because the return fuel mass is added
to the outbound "dry mass" during the outbound optimisation, which starves
the acceleration phase.

<p align="center">
  <img src="pictures/interstellar_simulation_plot.png" width="600" alt="Simulation plot">
  <br><sub><em>Matplotlib output — velocity, distance and mass profiles over the mission.</em></sub>
</p>

<p align="center">
  <img src="pictures/gui_oneway.gif" width="600" alt="GUI one-way demo">
  <br><sub><em>GUI animation — one-way + magsail scenario.</em></sub>
</p>

<p align="center">
  <img src="pictures/gui_roundtrip.gif" width="600" alt="GUI round-trip demo">
  <br><sub><em>GUI animation — round-trip + magsail scenario.</em></sub>
</p>

---

## Physics extensions (opt-in)

The base simulation is purely Newtonian with constant ISM density. More
realistic (but more expensive) physics models live in `physics_extensions.py`
and are activated via flags on `MissionConfig`:

| Flag | Effect |
|:---|:---|
| `use_relativistic=True` | Switches Tsiolkovsky → Marscher relativistic rocket equation. At 0.18 c the Δv error is ~2 %. |
| `use_ism_profile=True` | Replaces constant ρ_ISM with a 3-zone model (Local Bubble / Local Cloud / surrounding ISM). |
| `include_orbital_insertion=True` | Adds TRAPPIST-1e capture Δv budget (11.5 km/s) to the report. |

Example:

```python
from config import MissionConfig
cfg = MissionConfig(
    use_magsail=True,
    mission_mode="1",
    use_relativistic=True,
    use_ism_profile=True,
)
objective = legacy.calculate_total_time(params, cfg)
```

## Cost structure

The cost model separates **optimizable** costs from **fixed** costs:

**Optimizable (what the optimizer can affect):**
| Component | Unit cost | Typical range |
|:---|---:|---:|
| Payload | $50,000/kg | fixed at 1 kt |
| Structure | $10,000/kg | fixed at 1 kt |
| Shield | $50,000/kg | 2–4 kt (depends on v_max) |
| Magsail | $60,000/kg | 0.3–1 kt (when enabled) |
| Fuel | $500/kg | 500–2000 kt |
| Launch | $500/kg | = total mass to LEO |

**Fixed (not affected by the optimizer):**
- R&D + Infrastructure: **$20T** (one-time programme cost)

The $20T R&D is deliberately excluded from the optimization objective — it's a sunk cost that doesn't change with the mission design. The reports show both figures separately:
- **HW + Launch**: what the optimizer actually minimizes
- **Total**: HW + Launch + R&D (full programme cost)

## Known limitations

- **Newtonian by default.** Relativistic corrections are opt-in via
  `use_relativistic=True`. At 18 % c the error is ~2 %, but it grows
  quickly above 0.5 c.

- **ISM density is constant by default.** The 1D profile (`use_ism_profile=True`)
  is a rough 3-zone model, not a full turbulent ISM simulation.

- **Arrival speed of 500 m/s** is a bookkeeping target. With
  `include_orbital_insertion=True` the report shows the additional Δv
  needed for TRAPPIST-1e capture (~11.5 km/s), but it is not yet
  included in the trajectory optimisation.

- **Cost model is deliberately naive** — launch costs at a flat $500/kg,
  no learning curve, no in-orbit assembly. The figures should be treated as
  order-of-magnitude calibrations only.

- **No sensitivity analysis by default.** `physics_extensions.sensitivity_report`
  provides one-at-a-time and Monte-Carlo checks when called explicitly.

---

## Running the tests

```bash
python test_regression.py
```

Covers: Tsiolkovsky limit at zero density, finiteness of the objective,
monotonicity (no-magsail ≥ magsail), ODE mass conservation, determinism,
config immutability, bounds invariants, and GUI import/instantiation.

---

## Regenerating the reports

```bash
# 1. Run all three scenarios (~6 min total)
python scripts/run_all_scenarios.py

# 2. LaTeX report (requires pdflatex / MiKTeX)
python scripts/generate_latex_report.py
pdflatex LegacyResults.tex

# 3. Word report (requires python-docx)
python -m pip install python-docx
python scripts/generate_report.py
```
