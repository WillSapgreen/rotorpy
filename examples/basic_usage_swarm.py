"""
basic_usage_swarm.py
Run a single-vehicle trajectory or DOOT swarm from common/doot/cbf/mpc YAML sections.
Existing CLI arguments override YAML settings. XY or XYZ MPC is optional for Wendland DOOT.
"""


import os
import csv
import argparse
import json
from pathlib import Path
from swarm_configuration import load_config, validate_config, neighbor_count
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rotorpy.environments import EnvironmentBatch
from rotorpy.world import World

from rotorpy.vehicles.multirotor import BatchedMultirotorParams, BatchedMultirotor
from rotorpy.vehicles.crazyflie_params import quad_params
from rotorpy.controllers.quadrotor_control import BatchedSE3Control
from rotorpy.trajectories.velocity_reference import BatchedVelocityReference

from rotorpy.wind.default_winds import BatchedNoWind
from rotorpy.sensors.imu import BatchedImu
from rotorpy.sensors.external_mocap import BatchedMotionCapture
from rotorpy.estimators.wind_ekf import BatchedWindEKF

from rotorpy.coordinators.doot_cbf_coordinator import (
    BatchedDootCbfCoordinator,
    CbfConfig,
    DootConfig,
)

from rotorpy.utils.animate import animate
from rotorpy.utils.plotter import Plotter

import matplotlib
import matplotlib.pyplot as plt


def get_world_extents(world_obj) -> np.ndarray:
    """
    Return extents as np.array([xmin, xmax, ymin, ymax, zmin, zmax], dtype=float).

    RotorPy variants seen:
    - world.world is a dict containing {"bounds": {"extents": [...]}}
    - (older) world.bounds is a dict with key "extents"
    - (older) world.bounds is an object with attribute "extents"
    """
    # Preferred (your version): world.world["bounds"]["extents"]
    if hasattr(world_obj, "world") and isinstance(world_obj.world, dict):
        w = world_obj.world
        if "bounds" in w and isinstance(w["bounds"], dict) and "extents" in w["bounds"]:
            return np.asarray(w["bounds"]["extents"], dtype=float)

    # Fallbacks
    b = getattr(world_obj, "bounds", None)
    if b is not None:
        if isinstance(b, dict) and "extents" in b:
            return np.asarray(b["extents"], dtype=float)
        if hasattr(b, "extents"):
            return np.asarray(getattr(b, "extents"), dtype=float)

    raise RuntimeError(
        "Cannot find world extents. Expected world.world['bounds']['extents'] "
        "or world.bounds['extents'] or world.bounds.extents."
    )


def rejection_sample_xy(
    rng: np.random.Generator,
    num: int,
    mean_xy: np.ndarray,
    std_xy: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    batch_size: int = 2048,
) -> np.ndarray:
    """
    Rejection-sample 2D Gaussian points until `num` samples fall inside the box bounds.
    Returns (num, 2).
    """
    out = np.empty((0, 2), dtype=float)
    while out.shape[0] < num:
        batch = rng.normal(loc=mean_xy, scale=std_xy, size=(batch_size, 2))
        ok = (
            (batch[:, 0] >= x_min)
            & (batch[:, 0] <= x_max)
            & (batch[:, 1] >= y_min)
            & (batch[:, 1] <= y_max)
        )
        if np.any(ok):
            out = np.vstack([out, batch[ok]])
    return out[:num, :]


def sample_gmm_targets_xy_in_bounds(
    rng: np.random.Generator,
    num_samples: int,
    num_gmm_components: int,
    mean_des: np.ndarray,        # (num_gmm_components, 2)
    std_des: np.ndarray,         # (2,)
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    batch_size: int = 4096,
) -> np.ndarray:
    """
    Draw `num_samples` samples from an equal-weight 2D Gaussian mixture:
        k ~ Uniform{0..num_gmm_components-1}
        x ~ N(mean_des[k], diag(std_des^2))
    Rejection-sample so that returned samples lie inside [x_min, x_max] x [y_min, y_max].
    Returns (num_samples, 2).
    """
    out = np.empty((0, 2), dtype=float)
    while out.shape[0] < num_samples:
        # Choose num_gmm_components uniformly (equal weights)
        comp_ids = rng.integers(low=0, high=num_gmm_components, size=batch_size)

        # Vectorized Gaussian draw with diagonal covariance:
        # sample = mean_des[comp_id] + std_des * N(0,1)
        noise = rng.standard_normal((batch_size, 2)) * std_des.reshape(1, 2)
        batch = mean_des[comp_ids, :] + noise

        ok = (
            (batch[:, 0] >= x_min)
            & (batch[:, 0] <= x_max)
            & (batch[:, 1] >= y_min)
            & (batch[:, 1] <= y_max)
        )
        if np.any(ok):
            out = np.vstack([out, batch[ok]])

    return out[:num_samples, :]


def sample_box_gmm(rng, num, means, variance, lower, upper, batch_size=4096):
    """Bounded rejection sampling for a volumetric equal-weight GMM."""
    means, variance, lower, upper = [np.asarray(v, dtype=float)
                                    for v in (means, variance, lower, upper)]
    dimensions = len(lower)
    if (means.ndim != 2 or means.shape[1] != dimensions or len(means) == 0
            or variance.shape != (dimensions,) or upper.shape != lower.shape
            or not all(np.isfinite(a).all() for a in (means, variance, lower, upper))
            or np.any(variance <= 0) or np.any(upper <= lower)):
        raise ValueError("Invalid Gaussian sampling box or parameters.")
    accepted, count = [], 0
    for _ in range(1000):
        ids = rng.integers(len(means), size=batch_size)
        points = means[ids] + rng.standard_normal((batch_size, dimensions)) * np.sqrt(variance)
        points = points[np.all((points >= lower) & (points <= upper), axis=1)]
        accepted.append(points)
        count += len(points)
        if count >= num:
            return np.concatenate(accepted)[:num]
    raise ValueError("Too few samples inside the world; adjust the sampling mean/variance or clearance.")


def sample_swarm_geometry(common, world, rng):
    """Return GMM centers, display samples (XYZ), and initial vehicle positions."""
    bounds = get_world_extents(world).reshape(3, 2)
    dimensions = common["dimensions"]
    target, initial = common["target"], common["initial"]
    clearance = initial["boundary_clearance"]
    lower, upper = bounds[:, 0] + clearance, bounds[:, 1] - clearance
    if np.any(lower >= upper):
        raise ValueError("initial.boundary_clearance leaves no sampling volume.")
    lo, hi = np.asarray(target["center_min"]), np.asarray(target["center_max"])
    means = (hi - lo) * rng.random((common["num_gmm_components"], dimensions)) + lo
    if dimensions == 3:
        if np.any(lo < bounds[:, 0]) or np.any(hi > bounds[:, 1]):
            raise ValueError("3D target center ranges must lie within the world bounds.")
        targets = sample_box_gmm(rng, common["num_samples"], means, target["variance"],
                                 bounds[:, 0], bounds[:, 1])
        positions = sample_box_gmm(rng, common["num_vehicles"], [initial["mean_xyz"]],
                                   initial["variance_xyz"], lower, upper)
    else:
        # Keep the existing random draw order and 2D sampling implementation.
        samples = sample_gmm_targets_xy_in_bounds(
            rng, common["num_samples"], common["num_gmm_components"], means,
            np.sqrt(target["variance"]), *bounds[:2].ravel())
        xy = rejection_sample_xy(rng, common["num_vehicles"], np.asarray(initial["mean_xy"]),
                                  np.sqrt(initial["variance_xy"]),
                                  lower[0], upper[0], lower[1], upper[1])
        if not lower[2] <= initial["altitude"] <= upper[2]:
            raise ValueError("Initial altitude violates world bounds or initial clearance.")
        targets = np.column_stack((samples, np.full(len(samples), target["altitude"])))
        positions = np.column_stack((xy, np.full(len(xy), initial["altitude"])))
    return means, targets, positions


def boundary_clearance(points, extents):
    """Signed center-to-face distances ordered xmin/xmax/ymin/ymax/zmin/zmax."""
    p = np.asarray(points, dtype=float)
    bounds = np.asarray(extents, dtype=float).reshape(3, 2)
    return np.stack((p - bounds[:, 0], bounds[:, 1] - p), axis=-1).reshape(p.shape[:-1] + (6,))


def save_exit_diagnostics(results, world, path):
    """Record last simulated states; the padded common time is not an exit time."""
    from rotorpy.simulate import ExitStatus
    positions = np.asarray(results["state"]["x"])
    times = np.asarray(results["time"])
    bounds = get_world_extents(world)
    faces = np.array(["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"])
    rows = []
    for i, stop in enumerate(np.asarray(results["exit_timesteps"], dtype=int)):
        if not 1 <= stop <= len(positions):
            raise ValueError(f"Invalid exit timestep for agent {i}: {stop}")
        position = positions[stop - 1, i]
        distance = boundary_clearance(position, bounds)
        status = results["exits"][i]
        rows.append([i, times[stop - 1, i], *position,
                     boundary_clearance(positions[0, i], bounds).min(), distance.min(),
                     "|".join(faces[distance < 0]), status.value])
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["agent", "exit_time", "exit_x", "exit_y", "exit_z",
                         "initial_center_clearance", "exit_center_clearance",
                         "outside_faces", "exit_status"])
        writer.writerows(rows)
    failures = sum(status not in (ExitStatus.TIMEOUT, ExitStatus.COMPLETE) for status in results["exits"])
    outside = sum(bool(row[-2]) for row in rows)
    print(f"Exits: {failures}/{len(rows)} safety failures; {outside} last positions outside world bounds. "
          f"Details: {path}")


def convert_params_to_batched(all_params, device='cpu'):
    num_drones = len(all_params)

    # 1. Extract physical parameters into (N, 1) tensors
    # We use a list comprehension to pull the values from your list of dicts
    mass_list = [[d['mass']] for d in all_params]
    cdx_list  = [[d['c_Dx']] for d in all_params]
    cdy_list  = [[d['c_Dy']] for d in all_params]
    cdz_list  = [[d['c_Dz']] for d in all_params]

    # 2. Setup the output dictionary
    quad_params = {
        'mass': torch.tensor(mass_list, device=device).double(),
        'c_Dx': torch.tensor(cdx_list, device=device).double(),
        'c_Dy': torch.tensor(cdy_list, device=device).double(),
        'c_Dz': torch.tensor(cdz_list, device=device).double(),
    }

    # 3. Add Filter Defaults (These are not in all_quad_params)
    # Initial state (N, 9) - Starting level with near-zero velocity
    quad_params['xhat0'] = torch.zeros((num_drones, 9), device=device).double()
    quad_params['xhat0'][:, 3:6] = 0.01 # Prevent singularity in Jacobian

    # Initial Covariance (N, 9, 9)
    quad_params['P0'] = torch.eye(9, device=device).double().repeat(num_drones, 1, 1)

    # Process Noise (N, 9, 9)
    quad_params['Q'] = torch.eye(9, device=device).double().repeat(num_drones, 1, 1) * 0.1

    # Measurement Noise (N, 9, 9)
    quad_params['R'] = torch.eye(9, device=device).double().repeat(num_drones, 1, 1) * 0.01

    return quad_params


def write_basic_usage_swarm_2d_video(
    results,
    vis_output_path,
    x_min, x_max, y_min, y_max,
    num_vehicles,
    samples_xy,
    rng,
):
    """
    Batched results format:
      results["state"]["x"] : (T, B, 3) numpy
    """
    import cv2

    # ===================== Visualization bounds =====================
    vis_pad = 0.5
    vis_x_min, vis_x_max = x_min - vis_pad, x_max + vis_pad
    vis_y_min, vis_y_max = y_min - vis_pad, y_max + vis_pad

    # ===================== Extract trajectories =====================
    X = np.asarray(results["state"]["x"], dtype=float)  # (T,B,3)
    T, B, _ = X.shape
    if num_vehicles != B:
        raise ValueError(f"num_vehicles={num_vehicles} but results has B={B} vehicles.")

    traj_xy = X[:, :, :2]  # (T,B,2)
    num_frames = T

    print(f"[basic_usage_swarm] batched traj: T={T}, B={B}")

    # Pre-allocate offsets with NaNs (NaN points are not rendered by Matplotlib scatter)
    offsets = np.full((B, 2), np.nan, dtype=float)

    # ===================== Matplotlib setup =====================
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_xlim(vis_x_min, vis_x_max)
    ax.set_ylim(vis_y_min, vis_y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)

    # Target samples
    if samples_xy is not None and len(samples_xy) > 0:
        ax.scatter(
            samples_xy[:, 0],
            samples_xy[:, 1],
            s=60,  # sample radius
            c="k",
            alpha=0.45,
            marker="^",
            linewidths=0,
        )

    # Initial vehicle positions (k=0)
    XY0 = traj_xy[0, :, :]  # (B,2)

    colors = rng.random((B, 3))
    scat = ax.scatter(XY0[:, 0], XY0[:, 1], s=20, c=colors)

    fig.canvas.draw()

    # ===================== OpenCV writer =====================
    width, height = fig.canvas.get_width_height()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(vis_output_path, fourcc, 60, (width, height))

    # ===================== Frame loop =====================
    for k in range(num_frames):
        offsets[:, :] = traj_xy[k, :, :]  # (B,2)
        scat.set_offsets(offsets)
        ax.set_title(f"frame {k}/{num_frames-1}")

        fig.canvas.draw()

        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        buf = buf.reshape(height, width, 4)
        frame = buf[:, :, [3, 2, 1]]  # ARGB → BGR
        video.write(frame)

    video.release()
    plt.close(fig)

    print(f"[basic_usage_swarm] 2D video written to: {vis_output_path}")


def write_basic_usage_swarm_3d_video(
    results,
    vis_output_path_3d,
    x_min, x_max, y_min, y_max, z_min, z_max,
    num_vehicles,
    samples_xy,
    rng,
    elev: float = 20.0,
    azim: float = -60.0,
    fps: int = 60,
):
    """
    Batched results format:
      results["state"]["x"] : (T, B, 3) numpy
    """
    import cv2
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)

    # ===================== Visualization bounds =====================
    vis_pad = 0.5
    vis_x_min, vis_x_max = x_min - vis_pad, x_max + vis_pad
    vis_y_min, vis_y_max = y_min - vis_pad, y_max + vis_pad
    vis_z_min, vis_z_max = z_min - vis_pad, z_max + vis_pad

    if abs(vis_z_max - vis_z_min) < 1e-6:
        vis_z_min -= 1.0
        vis_z_max += 1.0

    # ===================== Extract trajectories =====================
    X = np.asarray(results["state"]["x"], dtype=float)  # (T,B,3)
    T, B, _ = X.shape
    if num_vehicles != B:
        raise ValueError(f"num_vehicles={num_vehicles} but results has B={B} vehicles.")

    traj_xyz = X[:, :, :3]  # (T,B,3)
    num_frames = T

    print(f"[basic_usage_swarm] 3D batched traj: T={T}, B={B}")

    # ===================== Matplotlib setup =====================
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.set_xlim(vis_x_min, vis_x_max)
    ax.set_ylim(vis_y_min, vis_y_max)
    ax.set_zlim(vis_z_min, vis_z_max)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    ax.view_init(elev=elev, azim=azim)

    try:
        ax.set_box_aspect((vis_x_max - vis_x_min, vis_y_max - vis_y_min, vis_z_max - vis_z_min))
    except Exception:
        pass

    # Accept XYZ targets; a two-column caller retains the historical z=0 display.
    if samples_xy is not None and len(samples_xy) > 0:
        ax.scatter(
            samples_xy[:, 0],
            samples_xy[:, 1],
            samples_xy[:, 2] if samples_xy.shape[1] == 3 else np.zeros(len(samples_xy)),
            s=60,
            c="k",
            alpha=0.45,
            marker="^",
            linewidths=0,
        )

    # Initial positions (k=0)
    X0 = traj_xyz[0, :, :]  # (B,3)

    colors = rng.random((B, 3))
    scat = ax.scatter(X0[:, 0], X0[:, 1], X0[:, 2], s=20, c=colors, depthshade=True)

    fig.canvas.draw()

    # ===================== OpenCV writer =====================
    width, height = fig.canvas.get_width_height()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(vis_output_path_3d, fourcc, fps, (width, height))

    # ===================== Frame loop =====================
    for k in range(num_frames):
        xs = traj_xyz[k, :, 0]
        ys = traj_xyz[k, :, 1]
        zs = traj_xyz[k, :, 2]

        scat._offsets3d = (xs, ys, zs)
        ax.set_title(f"3D frame {k}/{num_frames-1} | elev={elev:.1f}, azim={azim:.1f}")

        fig.canvas.draw()

        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        buf = buf.reshape(height, width, 4)
        frame = buf[:, :, [3, 2, 1]]  # ARGB → BGR
        video.write(frame)

    video.release()
    plt.close(fig)

    print(f"[basic_usage_swarm] 3D video written to: {vis_output_path_3d}")


def save_basic_usage_swarm_csv(results, csv_path):
    """
    Batched results format:
      results["state"]["x"] : (T, B, 3) numpy

    Output columns:
      vehicle, step, x, y, z
    """
    X = np.asarray(results["state"]["x"], dtype=float)  # (T,B,3)
    T, B, _ = X.shape

    with open(csv_path, "w", newline="") as f:
        stops = np.asarray(results.get("exit_timesteps", np.full(B, T)), dtype=int)
        w = csv.writer(f)
        w.writerow(["vehicle", "step", "x", "y", "z"])

        for i in range(B):
            Xi = X[:, i, :]  # (T,3)
            for step in range(stops[i]):
                w.writerow([i, step, Xi[step, 0], Xi[step, 1], Xi[step, 2]])


def save_agent_csv(agent_result, csv_path):
    """
    Save a single agent's position and velocity time series to a CSV file.

    Columns: step, x, y, z, vx, vy, vz
    """
    x = np.asarray(agent_result["state"]["x"], dtype=float)   # (T, 3)
    v = np.asarray(agent_result["state"]["v"], dtype=float)   # (T, 3)
    T = x.shape[0]

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "x", "y", "z", "vx", "vy", "vz"])
        for step in range(T):
            w.writerow([step,
                        x[step, 0], x[step, 1], x[step, 2],
                        v[step, 0], v[step, 1], v[step, 2]])


def save_swarm_animation(results, output_folder, output_name, world, target_positions_xy=None,
                         animate_wind=False):
    """
    Save a quadrotor-mesh animation (via animate.py) for all agents to the output folder.
    Filename: <output_name>_animation.mp4

    Parameters
    ----------
    target_positions_xy : (K, 2) or (K, 3) array or None
        Targets rendered at their supplied altitude; two-column inputs use z=0.

    Stopped agents remain at their final pose for display only; raw results
    retain their post-exit padding.
    """
    X = np.array(results["state"]["x"], dtype=float, copy=True)      # (T, B, 3)
    Q = np.array(results["state"]["q"], dtype=float, copy=True)      # (T, B, 4)
    W = np.array(results["state"]["wind"], dtype=float, copy=True)   # (T, B, 3)
    T_steps, B, _ = X.shape
    stops = np.asarray(results.get("exit_timesteps", np.full(B, T_steps)), dtype=int)
    for b, stop in enumerate(stops):
        if not 1 <= stop <= T_steps:
            raise ValueError(f"Agent {b} has invalid exit timestep {stop}.")
        valid_q = np.isfinite(Q[:stop, b]).all(axis=-1) & (np.linalg.norm(Q[:stop, b], axis=-1) > 0)
        if not valid_q.all():
            bad_step = int(np.flatnonzero(~valid_q)[0])
            raise ValueError(f"Agent {b} has an invalid quaternion at simulated step {bad_step}, before exit {stop}.")
        for values in (X, Q, W):
            values[stop:, b] = values[stop - 1, b]
    held = np.flatnonzero(stops < T_steps)
    if held.size:
        print(f"[basic_usage_swarm] Animation holds stopped agents at their last pose: {held.tolist()}")

    # Build rotation matrices (T, B, 3, 3)
    rot = np.stack(
        [Rotation.from_quat(Q[:, b, :]).as_matrix() for b in range(B)],
        axis=1,
    )  # (T, B, 3, 3)

    # Use drone-0 time vector
    times = np.asarray(results["time"], dtype=float)  # (T, B)
    time_vec = times[:, 0]  # (T,)

    # Preserve supplied target altitude in the animation.
    targets_3d = None
    if target_positions_xy is not None:
        targets_np = np.asarray(target_positions_xy, dtype=float)  # (K, 2)
        targets_3d = np.zeros((targets_np.shape[0], 3), dtype=float)
        targets_3d[:, :targets_np.shape[1]] = targets_np

    animation_filename = output_name + "_animation.mp4"

    animate(
        time_vec,
        X,
        rot,
        W,
        animate_wind=animate_wind,
        world=world,
        filename=animation_filename,
        save_dir=output_folder,
        target_positions=targets_3d,
        close_on_finish=True,
    )


def save_per_agent_outputs(results, world, output_folder, num_vehicles, output_name, plot=True):
    """
    For each agent i:
      - Create output_folder/<i:03d>/
      - Save per-agent plots (all types matching basic_usage.py)
      - Save per-agent CSV (step, x, y, z, vx, vy, vz)
    """
    for i in range(num_vehicles):
        agent_dir = os.path.join(output_folder, f"{i:03d}")
        os.makedirs(agent_dir, exist_ok=True)

        # Slice batched results → single-vehicle result dict
        stop = int(results["exit_timesteps"][i]) if "exit_timesteps" in results else len(results["time"])
        agent_result = {
            "time":               np.asarray(results["time"][:stop, i], dtype=float),
            "state":              {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["state"].items()},
            "control":            {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["control"].items()},
            "flat":               {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["flat"].items()},
            "imu_measurements":   {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["imu_measurements"].items()},
            "imu_gt":             {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["imu_gt"].items()},
            "mocap_measurements": {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["mocap_measurements"].items()},
            "state_estimate":     {k: np.asarray(v[:stop, i, ...], dtype=float)
                                   for k, v in results["state_estimate"].items()},
        }

        # --- Plots ---
        fname_prefix = f"{i:03d}"
        if plot:
            plotter = Plotter(agent_result, world)
            plotter.plot_results(
                plot_mocap=True,
                plot_estimator=True,
                plot_imu=True,
                fname=fname_prefix,
                save_dir=agent_dir,
                show=False,
            )
            plt.close("all")

        # --- Per-agent CSV ---
        agent_csv_path = os.path.join(agent_dir, fname_prefix + ".csv")
        save_agent_csv(agent_result, agent_csv_path)

        if (i + 1) % 10 == 0 or (i + 1) == num_vehicles:
            print(f"[per-agent] {i + 1}/{num_vehicles} agents done")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Single-vehicle or DOOT swarm simulation configured by YAML"
    )

    parser.add_argument("--config", help="YAML file with common, doot, cbf and mpc sections")
    parser.add_argument("--check-drone-collisions", action=argparse.BooleanOptionalAction,
                        help="Enable or disable drone-to-drone sphere collision checks")
    parser.add_argument("--drone-collision-radius", type=float,
                        help="Per-drone collision radius in metres")

    parser.add_argument("--num-vehicles", type=int, default=50,
                        help="Number of vehicles in the swarm (max 500)")

    parser.add_argument("--num-samples", type=int, default=125,
                        help="Number of target samples")

    parser.add_argument("--num-gmm-components", type=int, default=8,
                        help="Number of GMM components")

    parser.add_argument("--t-final", type=float, default=10.0,
                        help="Simulation final time (seconds)")

    parser.add_argument("--output-name", type=str, default="basic_usage_swarm",
                        help="Base output name (used for file prefixes)")

    parser.add_argument("--output-folder", type=str, default=None,
                        help=(
                            "Absolute path to the output folder. "
                            "Defaults to <script_dir>/<output_name>_out/ when not specified."
                        ))

    parser.add_argument("--elev", type=float, default=20.0,
                        help="3D camera elevation angle (degrees)")

    parser.add_argument("--azim", type=float, default=-60.0,
                        help="3D camera azimuth angle (degrees)")

    parser.add_argument("--no-3d-video", action="store_true",
                        help="Disable 3D OpenCV AVI output")

    parser.add_argument("--no-animation", action="store_true",
                        help="Disable quadrotor-mesh animation (animate.py / ffmpeg)")

    parser.add_argument("--no-per-agent-plots", action="store_true",
                        help="Disable per-agent plot and CSV generation")

    parser.add_argument("--headless", action="store_true",
                        help="Use the Agg (non-interactive) matplotlib backend for faster headless rendering")

    parser.add_argument("--use-cpu", action="store_true",
                        help="Force CPU even if CUDA is available")

    parser.add_argument("--use-mpc", action=argparse.BooleanOptionalAction,
                        help="Enable or disable MPC tracking for Wendland DOOT")

    # --- CBF options ---
    parser.add_argument("--use-cbf", action=argparse.BooleanOptionalAction,
                        help="Enable density-based Control Barrier Function (B-CBF)")

    parser.add_argument("--cbf-kde-bandwidth", type=float, default=0.3,
                        help="KDE Gaussian kernel bandwidth (default: 0.3)")

    parser.add_argument("--cbf-density-upper-bound", type=float, default=0.045,
                        help="Upper density bound rho_max (default: 0.045)")

    parser.add_argument("--cbf-density-lower-bound", type=float, default=0.011,
                        help="Lower density bound rho_min (default: 0.011)")

    parser.add_argument("--cbf-density-upper-gain", type=float, default=100.0,
                        help="CBF gain for upper density constraint (default: 100.0)")

    parser.add_argument("--cbf-density-lower-gain", type=float, default=1000.0,
                        help="CBF gain for lower density constraint (default: 1000.0)")

    # Load YAML first, then let explicitly supplied CLI arguments override it.
    preliminary, _ = parser.parse_known_args(argv)
    try:
        config = load_config(preliminary.config)
        common_cli = (
            "num_vehicles", "num_samples", "num_gmm_components", "t_final",
            "output_name", "output_folder", "elev", "azim", "no_3d_video",
            "no_animation", "no_per_agent_plots", "headless", "use_cpu",
            "check_drone_collisions", "drone_collision_radius",
        )
        cli_defaults = {key: config["common"][key] for key in common_cli}
        cbf_cli = ("kde_bandwidth", "density_upper_bound", "density_lower_bound",
                   "density_upper_gain", "density_lower_gain")
        cli_defaults.update({"cbf_" + key: config["cbf"][key] for key in cbf_cli})
        cli_defaults["use_cbf"] = config["cbf"]["enabled"]
        cli_defaults["use_mpc"] = config["mpc"]["enabled"]
        parser.set_defaults(**cli_defaults)
        args = parser.parse_args(argv)
        config["common"].update({key: getattr(args, key) for key in common_cli})
        config["cbf"].update({key: getattr(args, "cbf_" + key) for key in cbf_cli})
        config["cbf"]["enabled"] = args.use_cbf
        config["mpc"]["enabled"] = args.use_mpc
        # Relative CLI output paths use the caller's directory.
        if config["common"]["output_folder"] is not None:
            config["common"]["output_folder"] = str(Path(config["common"]["output_folder"]).expanduser().resolve())
        args.settings = validate_config(config)
        if args.use_cbf:
            CbfConfig(**{k: v for k, v in config["cbf"].items() if k != "enabled"})
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return args


def imu_parameters(noise_density, device=None):
    values = {"initial_bias": np.zeros(3), "noise_density": np.asarray(noise_density),
              "random_walk": np.zeros(3)}
    if device is not None:
        return {k: torch.as_tensor(v, device=device, dtype=torch.float64) for k, v in values.items()}
    return values


def mocap_parameters(settings, index=0):
    params = {key: np.full(3, settings[key]) for key in (
        "pos_noise_density", "vel_noise_density", "att_noise_density", "rate_noise_density")}
    params.update({key: settings[key] for key in (
        "vel_artifact_max", "vel_artifact_prob", "rate_artifact_max", "rate_artifact_prob")})
    params["vel_artifact_prob"] *= 1.0 + settings["vel_artifact_index_scale"] * index
    return params


def save_resolved_config(args, output_folder):
    if args.config is not None:
        import yaml
        args.settings["common"]["output_folder"] = str(Path(output_folder).resolve())
        with open(os.path.join(output_folder, "resolved_config.yaml"), "w") as stream:
            yaml.safe_dump(args.settings, stream, sort_keys=False)


def run_single(args):
    """Run the basic_usage.py experiment without importing its executing script."""
    from rotorpy.environments import Environment
    from rotorpy.vehicles.multirotor import Multirotor
    from rotorpy.controllers.quadrotor_control import SE3Control
    from rotorpy.trajectories.circular_traj import ThreeDCircularTraj
    from rotorpy.wind.default_winds import NoWind, SinusoidWind
    from rotorpy.sensors.imu import Imu
    from rotorpy.sensors.external_mocap import MotionCapture

    c = args.settings["common"]
    output_folder = c["output_folder"] or os.path.join(os.path.dirname(__file__), c["output_name"] + "_out")
    output_folder = os.path.abspath(output_folder)
    os.makedirs(output_folder, exist_ok=True)
    save_resolved_config(args, output_folder)
    print(f"Output folder: {output_folder}")
    world = World.from_file(c["world_file"])
    imu = Imu(imu_parameters(c["imu"]["accel_noise_density"]),
              imu_parameters(c["imu"]["gyro_noise_density"]),
              p_BS=np.zeros(3), R_BS=np.eye(3), sampling_rate=c["imu"]["sampling_rate"])
    mocap = MotionCapture(sampling_rate=c["sim_rate"],
                          mocap_params=mocap_parameters(c["mocap"]),
                          with_artifacts=c["mocap"]["artifacts_even_agents"])
    estimator = None
    if c["estimator"] == "wind_ukf":
        from rotorpy.estimators.wind_ukf import WindUKF
        estimator = WindUKF(quad_params)
    controller = SE3Control(quad_params)
    for key in ("kp_pos", "kd_pos"):
        setattr(controller, key, np.asarray(c["controller"][key], dtype=float))
    controller.kp_att = c["controller"]["kp_att"]
    controller.kd_att = c["controller"]["kd_att"]
    controller.kp_vel = 0.1 * controller.kp_pos
    trajectory = ThreeDCircularTraj(
        center=np.asarray(c["trajectory"]["center"]),
        radius=np.asarray(c["trajectory"]["radius"]),
        freq=np.asarray(c["trajectory"]["frequency"]),
    )
    wind = NoWind()
    if c["wind"]["kind"] == "sinusoid":
        wind = SinusoidWind(**{k: np.asarray(v) for k, v in c["wind"].items() if k != "kind"})
    vehicle = Multirotor(quad_params)
    initial = c["initial"]
    vehicle.initial_state = {
        "x": np.asarray(initial["position"], dtype=float),
        "v": np.asarray(initial["velocity"], dtype=float),
        "q": np.asarray(initial["quaternion"], dtype=float),
        "w": np.asarray(initial["body_rates"], dtype=float),
        "wind": np.zeros(3),
        "rotor_speeds": np.full(4, initial["rotor_speed"]),
    }
    simulation = Environment(vehicle=vehicle, controller=controller, trajectory=trajectory,
                             wind_profile=wind, imu=imu, mocap=mocap, estimator=estimator,
                             world=world, sim_rate=c["sim_rate"], safety_margin=c["safety_margin"])
    result = simulation.run(
        t_final=c["t_final"], use_mocap=c["use_mocap"], terminate=False,
        plot=c["plot"], plot_mocap=True, plot_estimator=True, plot_imu=True,
        animate_bool=not c["no_animation"], animate_wind=c["animate_wind"],
        verbose=c["verbose"], fname=os.path.join(output_folder, c["output_name"]),
    )
    simulation.save_to_csv(os.path.join(output_folder, c["output_name"] + ".csv"))
    return result


def build_doot_coordinator(config, world, component_means, targeted_positions):
    """Select the planner independently of the tracking controller."""
    doot = config["doot"]
    if not doot["enabled"]:
        return None
    n = config["common"]["num_vehicles"]
    idxs = list(range(n))
    if doot["algorithm"] == "legacy":
        legacy_fields = ("max_iter_primaldual", "use_random_sampling", "num_trial_move_samples",
                         "mean_trial_move", "var_trial_move", "min_displacement_norm",
                         "planar_std_threshold")
        doot_config = DootConfig(num_neighbors=neighbor_count(config),
                                 **{key: doot[key] for key in legacy_fields})
        cbf_config = None
        if config["cbf"]["enabled"]:
            cbf_config = CbfConfig(**{k: v for k, v in config["cbf"].items() if k != "enabled"})
            print(f"B-CBF enabled: bw={cbf_config.kde_bandwidth}, "
                  f"rho_max={cbf_config.density_upper_bound}, rho_min={cbf_config.density_lower_bound}")
        return BatchedDootCbfCoordinator(
            vehicles=[None] * n, velocity_max=doot["velocity_max"],
            targeted_positions=targeted_positions, doot_config=doot_config,
            apply_cbf=config["cbf"]["enabled"], cbf_config=cbf_config, idxs=idxs,
        )
    if doot["algorithm"] != "wendland":
        raise ValueError("Unknown DOOT algorithm.")
    if config["cbf"]["enabled"]:
        raise ValueError("B-CBF is not yet integrated with Wendland DOOT.")
    from rotorpy.coordinators.wendland_doot import DootSettings, Grid, gmm_target
    from rotorpy.coordinators.wendland_doot_coordinator import WendlandDootCoordinator

    dimensions = config["common"]["dimensions"]
    bounds = get_world_extents(world).reshape(3, 2)[:dimensions]
    w = doot["wendland"]
    resolution = w["grid_resolution"]
    resolution = [resolution] * dimensions if isinstance(resolution, int) else resolution
    grid = Grid(*[np.linspace(lo, hi, n) for (lo, hi), n in zip(bounds, resolution)])
    density = gmm_target(grid, component_means, config["common"]["target"]["variance"])
    settings = DootSettings(**{k: v for k, v in w.items() if k != "grid_resolution"})
    print(f"Wendland DOOT: CPU float64 solve every {doot['update_period']:g} s; "
          f"dimensions={dimensions}, grid={resolution}, terminal={w['terminal']}")
    return WendlandDootCoordinator(
        grid=grid, rho_target=density, settings=settings, idxs=idxs,
        update_period=doot["update_period"],
        device=targeted_positions.device, dtype=targeted_positions.dtype,
    )


def build_tracking_pipeline(config, batch_params, init_positions, device):
    """Select filtering + SE3 or MPC acceleration followed by attitude control."""
    common = config["common"]
    num_vehicles = len(init_positions["x"])
    dtype = torch.float64
    kp_pos = torch.tensor(common["controller"]["kp_pos"], device=device, dtype=dtype).repeat(num_vehicles, 1)
    kd_pos = torch.tensor(common["controller"]["kd_pos"], device=device, dtype=dtype).repeat(num_vehicles, 1)
    kp_att = torch.tensor([common["controller"]["kp_att"]], device=device, dtype=dtype).repeat(num_vehicles, 1)
    kd_att = torch.tensor([common["controller"]["kd_att"]], device=device, dtype=dtype).repeat(num_vehicles, 1)
    batched_controller = BatchedSE3Control(
        batch_params,
        num_vehicles,
        device=device,
        kp_pos=kp_pos, kd_pos=kd_pos,
        kp_att=kp_att, kd_att=kd_att)

    reference_kwargs = {}
    reference_type = BatchedVelocityReference
    if config["mpc"]["enabled"]:
        from rotorpy.controllers.low_level_mpc import MPCSettings
        from rotorpy.controllers.mpc_tracking_control import BatchedMPCTrackingControl
        from rotorpy.trajectories.ramp_reference import BatchedRampReference
        m = config["mpc"]
        settings = MPCSettings(**{key: m[key] for key in ("Q_x", "Q_u", "Nh", "gamma", "u_max")})
        batched_controller = BatchedMPCTrackingControl(
            batched_controller, m["update_period"], settings, dimensions=common["dimensions"])
        reference_kwargs["dimensions"] = common["dimensions"]
        reference_type = BatchedRampReference
        controlled_axes = "XYZ" if common["dimensions"] == 3 else "XY with separate altitude PD"
        print(f"MPC ({controlled_axes}): CPU float64 solve every {m['update_period']:g} s; "
              "attitude control at the simulation rate")
    batched_trajectory = reference_type(
        init_pos=init_positions["x"], init_yaw=common["trajectory"]["init_yaw"], init_time=0.,
        yaw_mode=common["trajectory"]["yaw_mode"],
        yaw_speed_eps=common["trajectory"]["yaw_speed_eps"], **reference_kwargs,
    )
    if hasattr(batched_trajectory, "set_vel_cmd"):
        batched_trajectory.set_vel_cmd(torch.zeros_like(init_positions["x"]))
    return batched_controller, batched_trajectory


def comparison_metadata(config, world):
    """Capture model and experiment settings while excluding output-only choices."""
    from copy import deepcopy
    metadata = deepcopy(config)
    for key in ("output_name", "output_folder", "world_file", "elev", "azim", "headless",
                "no_3d_video", "no_animation", "no_per_agent_plots", "plot", "verbose", "animate_wind"):
        metadata["common"].pop(key, None)
    metadata["mpc"].pop("enabled")
    metadata["world"] = world.world
    metadata["vehicle"] = quad_params
    return json.dumps(metadata, sort_keys=True,
                      default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item())


def save_tracking_diagnostics(results, coordinator, controller, path, config=None, world=None):
    """Save actual XYZ states and requested net accelerations before output rendering.

    Gravity is removed from SE3's mass-normalized thrust. These commands are not
    realized accelerations or physical power. Post-exit samples remain NaN.
    """
    times = np.asarray(results["time"])
    positions = np.asarray(results["state"]["x"])
    plan_times = np.asarray([row["time"] for row in coordinator.history])
    if not len(plan_times):
        return
    slots = np.searchsorted(plan_times, times[:, 0] + 1e-9, side="right") - 1
    if np.any(slots < 0):
        raise ValueError("Tracking samples precede the initial plan.")
    commands = np.asarray([row["velocity"] for row in coordinator.history])[slots]
    dimensions = coordinator.grid.dimensions
    nominal = np.zeros_like(positions)
    nominal[:, coordinator.get_indices(), :dimensions] = commands
    valid = np.isfinite(positions).all(axis=-1)
    nominal[~valid] = np.nan
    acceleration = np.array(results["control"]["cmd_acc"], dtype=float, copy=True)
    se3 = getattr(controller, "attitude_controller", controller)
    gravity = float(se3.params.g) if hasattr(se3, "params") else 9.81
    acceleration[..., 2] -= gravity
    acceleration[~valid] = np.nan
    values = dict(
        dimensions=dimensions, time=times, position=positions,
        velocity=np.asarray(results["state"]["v"]), nominal_velocity=nominal,
        nominal_velocity_xy=nominal[..., :2], reference_position=np.asarray(results["flat"]["x"]),
        reference_velocity=np.asarray(results["flat"]["x_dot"]),
        cmd_acceleration=acceleration, cmd_acceleration_xy=acceleration[..., :2],
        exit_timesteps=np.asarray(results["exit_timesteps"]),
        exit_status=np.asarray([status.value for status in results["exits"]]),
        tracking_mode="mpc" if hasattr(controller, "mpc") else "velocity_filter",
    )
    if config is not None and world is not None:
        values["comparison_metadata"] = comparison_metadata(config, world)
    for key in ("mpc_acceleration", "mpc_updated"):
        if key in results["control"]:
            values[key] = np.asarray(results["control"][key])
    np.savez_compressed(path, **values)


def run_world(args):
    import time

    # ------------------------------------------------------------
    # Headless backend (must be set before any plt import takes effect)
    # ------------------------------------------------------------
    if args.headless:
        matplotlib.use("Agg")

    config = args.settings
    common = config["common"]
    if common["mode"] == "single":
        return run_single(args)

    print("Start configuration")
    t0 = time.perf_counter()

    # ------------------------------------------------------------
    # Validate num-vehicles
    # ------------------------------------------------------------
    if args.num_vehicles > 500:
        raise ValueError(f"--num-vehicles cannot exceed 500 (got {args.num_vehicles})")

    # ------------------------------------------------------------
    # Resolve output folder
    # ------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_name = args.output_name

    if common["output_folder"] is not None:
        output_folder = common["output_folder"]
    else:
        output_folder = os.path.join(script_dir, output_name + "_out")

    os.makedirs(output_folder, exist_ok=True)
    print(f"Output folder: {output_folder}")
    save_resolved_config(args, output_folder)

    # ------------------------------------------------------------
    # Select the device, CPU or GPU
    # ------------------------------------------------------------
    if args.use_cpu:
        device = torch.device("cpu")
    else:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device}")
    dtype = torch.float64

    # ------------------------------------------------------------
    # Retrieve the common configuration
    # ------------------------------------------------------------
    num_vehicles = args.num_vehicles
    num_samples = args.num_samples
    num_gmm_components = args.num_gmm_components
    t_final = args.t_final

    world = World.from_file(common["world_file"])
    sampling_rate = common["sim_rate"]

    # ------------------------------------------------------------
    # Set up visualization bounds
    # ------------------------------------------------------------
    extents = get_world_extents(world)
    x_min, x_max, y_min, y_max, z_min, z_max = extents.tolist()

    # ------------------------------------------------------------
    # Fix the random seed
    # ------------------------------------------------------------
    seed = common["seed"]
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Construct the target positions
    # ------------------------------------------------------------
    if seed is not None and config["doot"]["algorithm"] == "wendland":
        np.random.seed(seed)
        torch.manual_seed(seed)
    mean_des, samples_xyz, positions_xyz = sample_swarm_geometry(common, world, rng)
    samples_xy = samples_xyz[:, :2]
    targeted_positions_tensor = torch.as_tensor(samples_xyz, device=device, dtype=dtype)
    coordinator = build_doot_coordinator(config, world, mean_des, targeted_positions_tensor)
    initial = common["initial"]
    init_rotor_speed = initial["rotor_speed"]
    x_init = torch.as_tensor(positions_xyz, device=device, dtype=dtype)
    initial_clearance = boundary_clearance(positions_xyz, extents).min()
    print(f"Minimum initial center-to-boundary clearance: {initial_clearance:.6g} m")

    init_positions = {
        "x": x_init,
        "v": torch.tensor(initial["velocity"], device=device, dtype=dtype).repeat(num_vehicles, 1),
        "q": torch.tensor(initial["quaternion"], device=device, dtype=dtype).repeat(num_vehicles, 1),
        "w": torch.tensor(initial["body_rates"], device=device, dtype=dtype).repeat(num_vehicles, 1),
        "wind": torch.zeros((num_vehicles, 3), device=device, dtype=dtype),
        "rotor_speeds": torch.full((num_vehicles, 4), init_rotor_speed, device=device, dtype=dtype),
    }

    # ------------------------------------------------------------
    # Initialize multirotors and controllers
    # ------------------------------------------------------------
    all_quad_params = [quad_params] * num_vehicles
    batch_params = BatchedMultirotorParams(all_quad_params, num_vehicles, device=device)

    batched_vehicle = BatchedMultirotor(
        batch_params,
        num_vehicles,
        init_positions,
        device=device,
        integrator="dopri5",
        control_abstraction="cmd_motor_speeds",
    )

    batched_controller, batched_trajectory = build_tracking_pipeline(
        config, batch_params, init_positions, device)

    # ------------------------------------------------------------
    # Initialize the wind profile
    # ------------------------------------------------------------
    batched_wind_profile = BatchedNoWind(num_vehicles)

    # ------------------------------------------------------------
    # Initialize the IMU
    # ------------------------------------------------------------
    imu_settings = common["imu"]
    batched_imu = BatchedImu(
        num_vehicles, device=device, sampling_rate=imu_settings["sampling_rate"],
        accelerometer_params=imu_parameters(imu_settings["accel_noise_density"], device),
        gyroscope_params=imu_parameters(imu_settings["gyro_noise_density"], device),
    )

    # ------------------------------------------------------------
    # Initialize the motion capture
    # ------------------------------------------------------------
    mocap_settings = common["mocap"]
    mocap_params_list = [
        {key: torch.as_tensor(value, dtype=dtype) for key, value in mocap_parameters(mocap_settings, i).items()}
        for i in range(num_vehicles)
    ]
    with_artifacts_list = [mocap_settings["artifacts_even_agents"] and (i % 2 == 0)
                           for i in range(num_vehicles)]
    batched_mocap = BatchedMotionCapture(
        num_vehicles, sampling_rate=sampling_rate, mocap_params=mocap_params_list,
        with_artifacts=with_artifacts_list, device=device,
    )
    batched_wind_ekf = None
    if common["estimator"] == "wind_ekf":
        batched_quad_params = convert_params_to_batched(all_quad_params, device=device)
        batched_wind_ekf = BatchedWindEKF(num_vehicles, batched_quad_params, device=device)

    # ------------------------------------------------------------
    # Initialize the environment
    # ------------------------------------------------------------
    sim_instance = EnvironmentBatch(
        vehicles=batched_vehicle,
        controllers=batched_controller,
        trajectories=batched_trajectory,
        coordinators=[coordinator] if coordinator is not None else None,
        imus=batched_imu,
        mocaps=batched_mocap,
        estimators=batched_wind_ekf,
        world=world,
        wind_profile=batched_wind_profile,
        sim_rate=sampling_rate,
        safety_margin=common["safety_margin"],
    )

    # Set initial state AFTER environment is created
    sim_instance.set_init(init_positions)

    # ------------------------------------------------------------
    # Run simulation
    # ------------------------------------------------------------
    print("Start simulation")
    t0 = time.perf_counter()

    results = sim_instance.run(
        t_final=t_final,
        use_mocap=common["use_mocap"],
        terminate=False,
        animate_bool=False,
        animate_wind=False,
        verbose=common["verbose"],
        check_drone_collisions=common["check_drone_collisions"],
        drone_collision_radius=common["drone_collision_radius"],
        fname=None,
    )

    t1 = time.perf_counter()
    print(f"Finish simulation in {t1 - t0:.3f} seconds")
    save_exit_diagnostics(results, world, os.path.join(output_folder, "exit_diagnostics.csv"))
    if coordinator is not None and config["doot"]["algorithm"] == "wendland":
        coordinator.save_diagnostics(os.path.join(output_folder, "wendland_plans.npz"))
        save_tracking_diagnostics(results, coordinator, batched_controller,
                                  os.path.join(output_folder, "tracking_diagnostics.npz"), config=config, world=world)
        if coordinator.history:
            peak = max(row["max_speed"] for row in coordinator.history)
            violation = max(row["constraint_violation"] for row in coordinator.history)
            print(f"Wendland plans: {len(coordinator.history)}; peak command speed={peak:.6g}; "
                  f"max squared-speed constraint excess={violation:.6g}")

    # Ensure all state arrays are numpy before post-processing
    for k, v in results["state"].items():
        if isinstance(v, list):
            results["state"][k] = np.asarray(v)

    # ------------------------------------------------------------
    # 2D OpenCV video
    # ------------------------------------------------------------
    print("Start 2D video output")
    t0 = time.perf_counter()

    vis_output_path = os.path.join(output_folder, output_name + "_2d.mp4")
    write_basic_usage_swarm_2d_video(
        results, vis_output_path,
        x_min, x_max, y_min, y_max,
        num_vehicles, samples_xy, rng
    )

    t1 = time.perf_counter()
    print(f"Finish 2D video output in {t1 - t0:.3f} seconds")

    # ------------------------------------------------------------
    # 3D OpenCV video
    # ------------------------------------------------------------
    if not args.no_3d_video:
        print("Start 3D video output")
        t0 = time.perf_counter()

        vis_output_path_3d = os.path.join(output_folder, output_name + "_3d.mp4")
        write_basic_usage_swarm_3d_video(
            results, vis_output_path_3d,
            x_min, x_max, y_min, y_max, z_min, z_max,
            num_vehicles, samples_xyz, rng,
            elev=args.elev, azim=args.azim,
            fps=60,
        )

        t1 = time.perf_counter()
        print(f"Finish 3D video output in {t1 - t0:.3f} seconds")

    # ------------------------------------------------------------
    # Quadrotor-mesh animation (animate.py / ffmpeg)
    # ------------------------------------------------------------
    if not args.no_animation:
        print("Start quadrotor animation output")
        t0 = time.perf_counter()

        save_swarm_animation(results, output_folder, output_name, world,
                              target_positions_xy=samples_xyz,
                              animate_wind=common["animate_wind"])

        t1 = time.perf_counter()
        print(f"Finish quadrotor animation output in {t1 - t0:.3f} seconds")

    # ------------------------------------------------------------
    # Combined CSV
    # ------------------------------------------------------------
    print("Start combined CSV output")
    t0 = time.perf_counter()

    csv_path = os.path.join(output_folder, output_name + ".csv")
    save_basic_usage_swarm_csv(results, csv_path)
    print(f"[basic_usage_swarm] Combined CSV written to: {csv_path}")

    t1 = time.perf_counter()
    print(f"Finish combined CSV output in {t1 - t0:.3f} seconds")

    # ------------------------------------------------------------
    # Per-agent plots and individual CSVs
    # ------------------------------------------------------------
    if not args.no_per_agent_plots:
        print("Start per-agent plot and CSV output")
        t0 = time.perf_counter()

        save_per_agent_outputs(results, world, output_folder, num_vehicles, output_name,
                               plot=common["plot"])

        t1 = time.perf_counter()
        print(f"Finish per-agent output in {t1 - t0:.3f} seconds")


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()

    args = parse_args()

    print(f"==== Start basic usage swarm ====")

    run_world(args)

    print(f"==== Finish basic usage swarm ====")

    t1 = time.perf_counter()

    print(f"Takes {t1 - t0:.3f} seconds")
