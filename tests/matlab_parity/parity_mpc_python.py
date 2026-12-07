"""Evaluate the production MPC on saved MATLAB-generated inputs.

Usage:
    python parity_mpc_python.py FIXTURE_DIR OUT_DIR

Does not load MATLAB reference outputs or modify inputs. The bounded solver
uses SciPy BVLS with tolerance 1e-12; comparison tolerances are configured
separately in parity_compare.py. Outputs match parity_run_mpc.m.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from rotorpy.controllers.low_level_mpc import LowLevelMPC, MPCSettings


def scalar(raw, key):
    a = np.asarray(raw[key], dtype=float)
    if a.size != 1 or not np.isfinite(a).all():
        raise ValueError(f'{key} must contain one finite scalar.')
    return float(a.ravel()[0])


def run(raw):
    nh = scalar(raw, 'Nh')
    bounded = scalar(raw, 'has_u_max')
    if nh < 1 or nh != int(nh):
        raise ValueError('Nh must be a positive integer.')
    if bounded not in (0, 1):
        raise ValueError('has_u_max must be zero or one.')
    settings = MPCSettings(Q_x=scalar(raw, 'Q_x'), Q_u=scalar(raw, 'Q_u'),
                           Nh=int(nh), gamma=scalar(raw, 'gamma'),
                           u_max=scalar(raw, 'u_max_value') if bounded else None)
    mpc = LowLevelMPC(scalar(raw, 'dt'), settings)
    u, n_active = mpc.control(*(raw[key] for key in ('pos', 'vel', 'p_ref', 'v_tgt', 'd')))
    out = dict(language='python', fixture=str(np.asarray(raw['name']).ravel()[0]).strip())
    for key in ('A', 'B', 'Q', 'R', 'M', 'K', 'P_inf', 'K_inf', 'P_seq', 'K_seq'):
        out[key] = getattr(mpc, key)
    out.update(
        recursion_matches_setup=float(np.array_equal(mpc.K_seq[0:1], mpc.K)),
        K0_minus_Kinf=mpc.K - mpc.K_inf,
        closed_loop_eig_abs=mpc.closed_loop_eig_abs.reshape(-1, 1),
        u=u, n_active=n_active, e_p=mpc.last['e_p'], e_v=mpc.last['e_v'],
    )
    if bounded:
        for key in ('H', 'F', 'lb', 'ub'):
            out[key] = getattr(mpc, key)
        for key in ('f', 'U_unc', 'U_full'):
            out[key] = mpc.last[key]
        out['active_mask'] = mpc.last['active_mask'].astype(float).reshape(1, -1)
        out['first_move_matches'] = float(np.array_equal(
            mpc.last_sequence[0].reshape(u.shape, order='F'), u))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('fixture_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    args = parser.parse_args()
    paths = sorted(args.fixture_dir.glob('fixture_*.mat'))
    if not paths:
        raise SystemExit(f'No fixture_*.mat files in {args.fixture_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f'MPC bounded solver: SciPy BVLS, tol={LowLevelMPC.QP_TOL:g}; '
          f'projected-gradient tolerance={LowLevelMPC.OPTIMALITY_TOL:g} * (1 + max|f|) per column')
    for path in paths:
        target = args.out_dir / path.name.replace('fixture_', 'python_', 1)
        out = run(loadmat(path))
        savemat(target, out, do_compression=False)
        print(f'wrote {target} (n_active={out["n_active"]})')


if __name__ == '__main__':
    main()
