# -*- coding: utf-8 -*-
"""Run all three scenarios and save results as pickles.

Usage:
    python scripts/run_all_scenarios.py

Produces: one_way_magsail_result.pkl, one_way_no_magsail_result.pkl,
          round_trip_magsail_result.pkl
"""
import os
import pickle
import sys
import warnings

# Ensure project root is on the path when run from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import legacy
from config import MissionConfig
from scripts.run_scenario import run_scenario

SCENARIOS = {
    'one_way_magsail': dict(use_magsail=True, mission_mode='1', min_brake_decel=0.001 * 9.81),
    'one_way_no_magsail': dict(use_magsail=False, mission_mode='1', min_brake_decel=legacy.ACCEL),
    'round_trip_magsail': dict(use_magsail=True, mission_mode='2', min_brake_decel=0.001 * 9.81),
}


def main():
    for name, kw in SCENARIOS.items():
        cfg = MissionConfig(shield_factor=1.5, max_fuel=1e9, return_payload=True, **kw)
        cfg, result, elapsed = run_scenario(name)
        out = {'cfg': cfg, 'result': result, 'elapsed': elapsed}
        with open(f'{name}_result.pkl', 'wb') as f:
            pickle.dump(out, f)
        print(f"  Saved {name}_result.pkl")


if __name__ == '__main__':
    main()
