# -*- coding: utf-8 -*-
"""Run one scenario and save the result as a pickle.

Usage:
    python scripts/run_scenario.py <scenario_name>

Valid scenario names: one_way_magsail, one_way_no_magsail, round_trip_magsail
"""
import sys
import os
import pickle
import warnings
import time

# Ensure project root is on the path when run from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import legacy
from config import MissionConfig

SCENARIOS = {
    'one_way_magsail': dict(use_magsail=True, mission_mode='1', min_brake_decel=0.001 * 9.81),
    'one_way_no_magsail': dict(use_magsail=False, mission_mode='1', min_brake_decel=legacy.ACCEL),
    'round_trip_magsail': dict(use_magsail=True, mission_mode='2', min_brake_decel=0.001 * 9.81),
}


def run_scenario(name, maxiter=80, popsize=20, tol=0.01, seed=None):
    """Run one scenario and return (cfg, result, elapsed)."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}. Choose from {list(SCENARIOS)}")

    kw = SCENARIOS[name]
    cfg = MissionConfig(shield_factor=1.5, max_fuel=1e9, return_payload=True, **kw)
    bounds = cfg.with_bounds_for(cfg.use_magsail)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        t0 = time.time()
        result = legacy.differential_evolution(
            func=legacy.calculate_total_time, bounds=bounds, args=(cfg,),
            strategy='best1bin', maxiter=maxiter, popsize=popsize, tol=tol,
            mutation=(0.5, 1.0), recombination=0.7, disp=False,
            updating='deferred', workers=1, seed=seed,
        )
        elapsed = time.time() - t0

    return cfg, result, elapsed


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'one_way_magsail'
    cfg, result, elapsed = run_scenario(name)

    out = {'cfg': cfg, 'result': result, 'elapsed': elapsed}
    with open(f'{name}_result.pkl', 'wb') as f:
        pickle.dump(out, f)

    print(f'{name}: obj={result.fun:.6e} s ({result.fun / legacy.SECS_PER_YEAR:.4f} yr)'
          f'  success={result.success}  time={elapsed:.1f}s')


if __name__ == '__main__':
    main()
