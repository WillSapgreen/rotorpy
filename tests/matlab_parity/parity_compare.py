"""Compare Python outputs with MATLAB references in dependency order.

Usage:
    python parity_compare.py PYTHON_DIR MATLAB_DIR [--group planner|mpc]

Every reference fixture must have a Python output and vice versa. Missing
required fields, unknown output fields and nonfinite values fail comparison.
Planner star_target_seq is intentionally excluded by the agreed test scope.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PLANNER_ORDER = ["star_target", "K_agent", "K_field", "D_x", "D_y", "agents_ag", "target_ag",
                 "K_reg", "rho_target_at_agents", "w", "alpha_iter", "lambda_iter", "velocity_iter",
                 "w_seq", "alpha_seq", "lambda_seq", "velocity_seq", "rollout_pos", "rollout_alpha"]
PLANNER_OPTIONAL = {"K_reg", "rho_target_at_agents", "rollout_pos", "rollout_alpha"}
MPC_ORDER = ["A", "B", "Q", "R", "P_inf", "K_inf", "M", "P_seq", "K_seq", "K",
             "recursion_matches_setup", "K0_minus_Kinf", "closed_loop_eig_abs", "e_p", "e_v",
             "H", "F", "lb", "ub", "f", "U_unc", "active_mask", "U_full",
             "u", "n_active", "first_move_matches"]
MPC_BOX = {"H", "F", "lb", "ub", "f", "U_unc", "active_mask", "U_full", "first_move_matches"}
EXACT = {"n_active", "active_mask", "recursion_matches_setup", "first_move_matches"}
METADATA = {"language", "fixture", "matlab_version"}
ROWS = {"alpha_iter": "snapshot", "lambda_iter": "snapshot", "velocity_iter": "snapshot",
        "w_seq": "plan", "alpha_seq": "plan", "lambda_seq": "plan", "velocity_seq": "plan",
        "rollout_pos": "rollout step", "rollout_alpha": "rollout step",
        "P_seq": "Riccati step", "K_seq": "Riccati step", "U_unc": "horizon step",
        "U_full": "horizon step", "u": "agent"}


def output_keys(data):
    return {key for key in data if not key.startswith('__')} - METADATA


def compare_file(py_path, ml_path, atol, rtol, group='planner'):
    py, ml = loadmat(py_path), loadmat(ml_path)
    print(f"\n=== {py_path.stem.replace('python_', '')} "
          f"(MATLAB {str(ml.get('matlab_version', ['?'])[0]).strip()}) ===")
    present = output_keys(py) | output_keys(ml)
    if group == 'planner':
        order = PLANNER_ORDER
        required = set(order) - PLANNER_OPTIONAL
        if 'K_reg' in present:
            required.add('K_reg')
        if 'rho_target_at_agents' in present:
            required.add('rho_target_at_agents')
        if not {'K_reg', 'rho_target_at_agents'} & present:
            required.add('K_reg')  # At least one terminal-cost branch must be exposed.
        if {'rollout_pos', 'rollout_alpha'} & present:
            required.update(('rollout_pos', 'rollout_alpha'))
        ignored = {'star_target_seq'}
        if 'star_target_seq' in present:
            print('SKIP star_target_seq: rotating-target generation excluded by agreed scope')
    else:
        order = MPC_ORDER
        required = set(order) - MPC_BOX
        if MPC_BOX & present:
            required.update(MPC_BOX)
        ignored = set()
    unknown = present - set(order) - ignored
    failed = bool(unknown)
    if unknown:
        print('FAIL unrecognized output fields: ' + ', '.join(sorted(unknown)))
    for key in order:
        if key not in required and key not in present:
            continue
        if key not in py or key not in ml:
            missing = 'both outputs' if key not in py and key not in ml else ('Python' if key not in py else 'MATLAB')
            print(f'FAIL {key:24s} missing from {missing}')
            failed = True
            continue
        a, b = np.asarray(py[key], float), np.asarray(ml[key], float)
        if a.shape != b.shape:
            if a.size == b.size and np.squeeze(a).shape == np.squeeze(b).shape:
                a, b = np.squeeze(a), np.squeeze(b)
            else:
                print(f'FAIL {key:24s} shape python {a.shape} vs matlab {b.shape}')
                failed = True
                continue
        if a.size == 0:
            print(f'FAIL {key:24s} empty array')
            failed = True
            continue
        finite = np.isfinite(a) & np.isfinite(b)
        with np.errstate(invalid='ignore', over='ignore'):
            err = np.abs(a - b)
            good = finite & ((a == b) if key in EXACT else (err <= atol + rtol * np.abs(b)))
        ok = bool(np.all(good))
        scale = float(np.max(np.abs(b))) if np.isfinite(b).all() else float('inf')
        max_err = float(err.max()) if finite.all() else float('inf')
        rel = max_err / scale if np.isfinite(scale) and scale > 0 else max_err
        line = (f"{'PASS' if ok else 'FAIL'} {key:24s} shape {str(b.shape):14s} "
                f'max abs {max_err:.3e}  scale {scale:.3e}  max abs/scale {rel:.3e}')
        if not ok and key in ROWS and b.ndim > 0:
            bad = np.any((~good).reshape(b.shape[0], -1), axis=1)
            line += f'  first bad {ROWS[key]} index {int(np.argmax(bad))} (zero-based)'
        if not finite.all():
            line += '  nonfinite values are not accepted'
        print(line)
        failed |= not ok
    return failed


def compare_directories(python_dir, matlab_dir, atol=1e-9, rtol=1e-7, group='planner'):
    if group not in ('planner', 'mpc'):
        raise ValueError('group must be planner or mpc.')
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError('Comparison tolerances must be finite and nonnegative.')
    py = {p.name[len('python_'):]: p for p in Path(python_dir).glob('python_*.mat')}
    ml = {p.name[len('matlab_'):]: p for p in Path(matlab_dir).glob('matlab_*.mat')}
    if not ml:
        raise ValueError(f'No matlab_*.mat references in {matlab_dir}')
    failed = []
    names = sorted(set(py) | set(ml))
    for name in names:
        if name not in py or name not in ml:
            print(f"\nFAIL {name}: missing {'Python output' if name not in py else 'MATLAB reference'}")
            failed.append(name)
            continue
        if compare_file(py[name], ml[name], atol, rtol, group):
            failed.append(name)
    print(f'\n{len(names) - len(failed)}/{len(names)} fixtures passed'
          + (f"; failed: {', '.join(failed)}" if failed else ''))
    return bool(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('python_dir', type=Path)
    parser.add_argument('matlab_dir', type=Path)
    parser.add_argument('--group', choices=('planner', 'mpc'), default='planner')
    parser.add_argument('--atol', type=float, default=1e-9)
    parser.add_argument('--rtol', type=float, default=1e-7)
    args = parser.parse_args()
    try:
        failed = compare_directories(args.python_dir, args.matlab_dir, args.atol, args.rtol, args.group)
    except ValueError as exc:
        parser.error(str(exc))
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
