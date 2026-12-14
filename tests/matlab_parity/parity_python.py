"""Run the production Python Wendland DOOT planner on parity fixtures.

Outputs use the same array names and shapes as run_parity_matlab.m.

Usage:
    python parity_python.py FIXTURE_DIR OUT_DIR
"""
import argparse
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from rotorpy.coordinators.wendland_doot import (DootSettings, Grid, WendlandDootPlanner,
                                                primal_dual, star_target)


def load_fixture(path):
    raw = loadmat(path)

    def scalar(key):
        return float(np.asarray(raw[key]).ravel()[0])

    def text(key):
        return str(np.asarray(raw[key]).ravel()[0]).strip()

    kwargs = {}
    for f in fields(DootSettings):
        # Chunk size is a Python execution setting absent from the original MATLAB fixtures.
        if f.name == "integral_chunk_size" and f.name not in raw:
            continue
        if f.name == "terminal":
            kwargs[f.name] = text(f.name)
        elif f.name in ("pd_iters", "integral_chunk_size"):
            kwargs[f.name] = int(round(scalar(f.name)))
        else:
            kwargs[f.name] = scalar(f.name)
    return dict(
        name=text("name"),
        settings=DootSettings(**kwargs),
        grid=Grid(np.asarray(raw["grid_x"], float).ravel(), np.asarray(raw["grid_y"], float).ravel()),
        positions=np.asarray(raw["positions"], float).reshape(-1, raw["positions"].shape[-2], 2),
        rho=np.atleast_2d(np.asarray(raw["rho_target"], float)),
        alpha0=np.asarray(raw["alpha0"], float).ravel(),
        lambda0=np.asarray(raw["lambda0"], float).ravel(),
        snapshot_iters=[int(round(k)) for k in np.asarray(raw["snapshot_iters"]).ravel()],
        rollout_steps=int(round(scalar("rollout_steps"))),
        rollout_dt=scalar("rollout_dt"),
        star=(scalar("star_phase"), scalar("star_r0"), scalar("star_A"),
              int(round(scalar("star_m"))), scalar("star_sigma")),
    )


def new_planner(fx):
    planner = WendlandDootPlanner(fx["grid"], fx["settings"])
    planner.alpha = fx["alpha0"].copy()
    planner.lam = fx["lambda0"].copy()
    return planner


def run(fx):
    settings, grid = fx["settings"], fx["grid"]
    P, N, _ = fx["positions"].shape
    out = dict(language="python", fixture=fx["name"])

    # Repeated solves through the production planner class, carrying its own warm starts.
    planner = new_planner(fx)
    out["alpha_seq"] = np.zeros((P, N))
    out["lambda_seq"] = np.zeros((P, N))
    out["w_seq"] = np.zeros((P, N))
    out["velocity_seq"] = np.zeros((P, N, 2))
    for p in range(P):
        velocity = planner.step(fx["positions"][p], fx["rho"][p])
        if p == 0:
            first = planner.last
        out["alpha_seq"][p] = planner.alpha
        out["lambda_seq"][p] = planner.lam
        out["w_seq"][p] = planner.last["w"]
        out["velocity_seq"][p] = velocity

    # First-solve intermediates.
    kernels, integral, w = first["kernels"], first["integral"], first["w"]
    for key in ("K_agent", "K_field", "D_x", "D_y"):
        out[key] = kernels[key]
    out["agents_ag"] = integral["agents_ag"]
    out["target_ag"] = integral["target_ag"].reshape(-1, 1)
    if settings.terminal == "l2":
        out["K_reg"] = integral["K_reg"]
    else:
        out["rho_target_at_agents"] = integral["rho_target_at_agents"].reshape(-1, 1)
    out["w"] = w.reshape(-1, 1)

    # Iteration snapshots: rerun the deterministic solver for k iterations from the same start.
    S = len(fx["snapshot_iters"])
    out["alpha_iter"] = np.zeros((S, N))
    out["lambda_iter"] = np.zeros((S, N))
    out["velocity_iter"] = np.zeros((S, N, 2))
    for s, k in enumerate(fx["snapshot_iters"]):
        a, l = primal_dual(kernels, integral, w, replace(settings, pd_iters=k),
                           fx["alpha0"], fx["lambda0"])
        out["alpha_iter"][s] = a
        out["lambda_iter"][s] = l
        out["velocity_iter"][s] = -np.column_stack((kernels["D_x"] @ a, kernels["D_y"] @ a))

    # First-order rollout p_next = p + dt * v against the first target density.
    R = fx["rollout_steps"]
    if R > 0:
        planner = new_planner(fx)
        pos = fx["positions"][0].copy()
        out["rollout_pos"] = np.zeros((R + 1, N, 2))
        out["rollout_alpha"] = np.zeros((R, N))
        out["rollout_pos"][0] = pos
        for r in range(R):
            pos = pos + fx["rollout_dt"] * planner.step(pos, fx["rho"][0])
            out["rollout_pos"][r + 1] = pos
            out["rollout_alpha"][r] = planner.alpha

    phase, r0, amp, petals, sigma = fx["star"]
    out["star_target"] = star_target(grid, phase, r0, amp, petals, sigma).reshape(-1, 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.fixture_dir.glob("fixture_*.mat"))
    if not paths:
        raise SystemExit(f"No fixture_*.mat files in {args.fixture_dir}")
    for path in paths:
        fx = load_fixture(path)
        target = args.out_dir / path.name.replace("fixture_", "python_")
        savemat(target, run(fx), do_compression=False)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
