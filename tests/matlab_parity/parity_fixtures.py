"""Write shared planner inputs for the MATLAB/Python Wendland DOOT comparison.

Each fixture holds inputs only: agent positions, grid axes, normalized target
density, planner settings and the starting alpha/lambda. MATLAB and Python then
compute every output independently from the same file.

Usage:
    python parity_fixtures.py OUT_DIR
    python parity_fixtures.py OUT_DIR --npz wendland_plans.npz --config resolved_config.yaml
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.io import savemat

from rotorpy.coordinators.wendland_doot import DootSettings, Grid, star_target

STAR = dict(star_r0=3.5, star_A=1.25, star_m=5, star_sigma=1.5)


def asymmetric_density(grid):
    """Smooth, nonnegative and deliberately asymmetric in x and y."""
    p = grid.points
    bump = np.exp(-((p[:, 0] - 0.7)**2 / 1.5 + (p[:, 1] + 0.4)**2 / 0.8))
    tilt = 1.0 + 0.25 * np.tanh(p[:, 0]) - 0.1 * np.tanh(p[:, 1])
    return grid.normalize(bump * tilt + 0.02)


def fixture(name, grid, positions, rho, settings, alpha0=None, lambda0=None,
            snapshot_iters=(1, 2, 10, 100, 500), rollout_steps=0, rollout_dt=0.85,
            star_phase=0.3):
    positions = np.asarray(positions, dtype=float)
    if positions.ndim == 2:
        positions = positions[None]
    rho = np.atleast_2d(np.asarray(rho, dtype=float))
    if rho.shape[0] == 1 and positions.shape[0] > 1:
        rho = np.repeat(rho, positions.shape[0], axis=0)
    n = positions.shape[1]
    iters = [k for k in snapshot_iters if k <= settings.pd_iters]
    if settings.pd_iters not in iters:
        iters.append(settings.pd_iters)
    out = dict(
        name=name,
        positions=positions,                                  # (P, N, 2)
        rho_target=rho,                                       # (P, G), column-major grid order
        grid_x=grid.x.reshape(1, -1),
        grid_y=grid.y.reshape(1, -1),
        alpha0=np.zeros((n, 1)) if alpha0 is None else np.reshape(alpha0, (n, 1)).astype(float),
        lambda0=np.zeros((n, 1)) if lambda0 is None else np.reshape(lambda0, (n, 1)).astype(float),
        snapshot_iters=np.asarray(iters, dtype=float).reshape(1, -1),
        rollout_steps=float(rollout_steps),
        rollout_dt=float(rollout_dt),
        star_phase=float(star_phase),
        **{k: float(v) for k, v in STAR.items()},
    )
    for key, value in asdict(settings).items():
        out[key] = value if isinstance(value, str) else float(value)
    return out


def builtin_fixtures():
    small_grid = Grid(np.linspace(-3.0, 4.0, 23), np.linspace(-2.5, 3.5, 19))
    small_pos = np.array([[-1.2, 0.3], [0.4, -0.9], [1.7, 1.1], [0.1, 0.6],
                          [-0.5, -1.4], [2.6, -0.2], [0.9, 2.3]])
    small_rho = asymmetric_density(small_grid)
    unequal_l2 = DootSettings(h_agent=1.6, h_field=2.2, terminal="l2")
    unequal_kl = DootSettings(h_agent=1.6, h_field=2.2, terminal="kl")

    # One agent outside the grid exercises interp2/RegularGridInterpolator fill values.
    kl_pos = np.vstack([small_pos, [[4.6, -2.9]]])

    # Coincident pair, a pair just inside the support and a pair just outside it.
    h = 1.5
    edge_pos = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0],
                         [1.0 + h * (1 - 1e-6), 1.0], [-2.0, -1.0], [-2.0, -1.0 + h * (1 + 1e-6)]])
    edge = DootSettings(h_agent=h, h_field=h, pd_iters=50, terminal="l2")

    big_grid = Grid(np.linspace(-8.0, 8.0, 100), np.linspace(-8.0, 8.0, 100))
    big_pos = np.random.default_rng(10).normal(0.0, np.sqrt(3.0), size=(50, 2))
    big_rho = star_target(big_grid, 0.3, STAR["star_r0"], STAR["star_A"],
                          STAR["star_m"], STAR["star_sigma"])

    return [
        fixture("small_l2_cold", small_grid, small_pos, small_rho, unequal_l2, rollout_steps=5),
        fixture("small_l2_warm", small_grid, small_pos, small_rho, unequal_l2,
                alpha0=[5.0, -6.0, 3.5, -4.5, 6.0, -3.0, 4.0],
                lambda0=[0.0, 0.3, 0.0, 1.2, 0.05, 0.0, 0.7]),
        fixture("small_kl_warm", small_grid, kl_pos, small_rho, unequal_kl,
                alpha0=[14.0, -1.0, 0.5, -0.8, 1.0, -0.3, 0.6, 0.2],
                lambda0=[0.0, 0.1, 0.0, 0.4, 0.0, 0.0, 0.2, 0.0]),
        fixture("edge_l2", small_grid, edge_pos, small_rho, edge, snapshot_iters=(1, 50)),
        fixture("star_l2_default", big_grid, big_pos, big_rho, DootSettings(),
                snapshot_iters=(1, 500), rollout_steps=3),
    ]


def replay_fixture(npz_path, config_path):
    data = np.load(npz_path)
    if data["positions"].shape[-1] != 2 or "grid_z" in data:
        raise ValueError("MATLAB planner replay is 2D only; 3D numerical tests run in Python.")
    settings = DootSettings()
    if config_path is None:
        print("WARNING replay uses DootSettings defaults; pass --config resolved_config.yaml to confirm them.")
    else:
        import yaml
        with open(config_path) as f:
            values = yaml.safe_load(f)["doot"]["wendland"]
        fields = asdict(settings).keys()
        settings = DootSettings(**{k: values[k] for k in fields if k in values})
    grid = Grid(data["grid_x"], data["grid_y"])
    # The recorded run started from zero alpha/lambda and warm-started every later plan.
    return fixture("replay_npz", grid, data["positions"], data["target_density"], settings,
                   snapshot_iters=(1, settings.pd_iters))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--npz", type=Path, help="wendland_plans.npz from a RotorPy run")
    parser.add_argument("--config", type=Path, help="resolved_config.yaml from the same run")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = builtin_fixtures()
    if args.npz is not None:
        fixtures.append(replay_fixture(args.npz, args.config))
    for fx in fixtures:
        path = args.out_dir / f"fixture_{fx['name']}.mat"
        savemat(path, fx, do_compression=False)
        print(f"wrote {path}  P={fx['positions'].shape[0]} N={fx['positions'].shape[1]} "
              f"G={fx['rho_target'].shape[1]} terminal={fx['terminal']}")


if __name__ == "__main__":
    main()
