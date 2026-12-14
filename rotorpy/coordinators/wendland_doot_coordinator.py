"""RotorPy coordinator adapter for the 2D/3D Wendland DOOT planner.

The numerical solve currently runs in NumPy on the CPU. Commands are returned
as torch tensors on the simulation device. Planning is separate from the
existing velocity-reference filter and SE3 vehicle tracking.
"""
import math

import numpy as np
import torch

from rotorpy.coordinators.wendland_doot import DootSettings, WendlandDootPlanner


class WendlandDootCoordinator:
    def __init__(self, *, grid, rho_target, idxs, update_period=0.85,
                 settings=None, device='cpu', dtype=torch.float64):
        indices = np.asarray(idxs)
        if (indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or len(np.unique(indices)) != len(indices)):
            raise ValueError('idxs must be distinct nonnegative integer drone indices.')
        if (isinstance(update_period, bool) or not np.isfinite(update_period)
                or update_period <= 0):
            raise ValueError('update_period must be positive and finite.')
        self._idxs = indices.astype(int, copy=True)
        self.update_period = float(update_period)
        self.grid = grid
        self.rho_target = grid.normalize(rho_target).copy()
        self.planner = WendlandDootPlanner(grid, settings or DootSettings())
        self.device = torch.device(device)
        self.dtype = dtype
        self._vel_cmds = torch.zeros((len(indices), 3), device=self.device, dtype=dtype)
        self._origin = None
        self._next_time = None
        self._last_call = None
        self.history = []
        self._plan = None

    def get_indices(self):
        return self._idxs.copy()

    def get_vel_cmds(self):
        return self._vel_cmds

    def get_plan(self):
        """Latest plan event for reference generators; unchanged between solves."""
        if self._plan is None:
            raise RuntimeError('Call step before requesting a plan.')
        return {key: value.clone() if torch.is_tensor(value) else value
                for key, value in self._plan.items()}

    def step(self, cur_time, states):
        """Plan at the first call and each update period; otherwise hold velocity.

        states are ordered like idxs. All members keep their identity, including
        drones whose last pose is retained after a simulator safety stop.
        No final speed clipping or B-CBF projection is applied to the MATLAB law.
        """
        t = float(cur_time)
        if not math.isfinite(t):
            raise ValueError('Coordinator time must be finite.')
        if len(states) != len(self._idxs):
            raise ValueError('Coordinator state count must match idxs.')
        tolerance = 1e-9 * max(1.0, abs(t), self.update_period)
        if self._last_call is not None and t < self._last_call - tolerance:
            raise ValueError('Coordinator time moved backwards; construct a new coordinator.')
        self._last_call = t
        if self._next_time is not None and t < self._next_time - tolerance:
            return
        xyz = torch.stack([torch.as_tensor(s['x'], device=self.device, dtype=self.dtype)
                           for s in states])
        if xyz.shape != (len(states), 3):
            raise ValueError('Each coordinator position must have shape (3,).')
        xyz = xyz.detach().cpu().numpy()
        if not np.all(np.isfinite(xyz)):
            raise ValueError('Coordinator positions must be finite.')
        positions = xyz[:, :self.grid.dimensions]
        velocity = self.planner.step(positions, self.rho_target)
        self._vel_cmds.zero_()
        self._vel_cmds[:, :self.grid.dimensions] = torch.as_tensor(velocity, dtype=self.dtype, device=self.device)
        self._plan = dict(plan_id=len(self.history), time=t,
                          positions=torch.as_tensor(xyz, device=self.device, dtype=self.dtype).clone(),
                          velocity=self._vel_cmds.clone())
        self.history.append(dict(
            time=t, positions=positions.copy(), velocity=velocity.copy(),
            alpha=self.planner.alpha.copy(), lam=self.planner.lam.copy(),
            max_speed=self.planner.last['max_speed'],
            constraint_violation=self.planner.last['constraint_violation'],
        ))
        if self._origin is None:
            self._origin = t
        # Anchor the schedule to the first call to avoid accumulated timing drift.
        slot = math.floor((t - self._origin + tolerance) / self.update_period)
        self._next_time = self._origin + (slot + 1) * self.update_period

    def save_diagnostics(self, path):
        """Save planner inputs/outputs for later MATLAB comparison, not a parity claim."""
        if not self.history:
            return
        values = {key: np.asarray([row[key] for row in self.history])
                  for key in self.history[0]}
        if self.grid.dimensions == 3:
            values["grid_z"] = self.grid.z
        np.savez_compressed(path, dimensions=self.grid.dimensions,
                            h_agent=self.planner.settings.h_agent,
                            grid_x=self.grid.x, grid_y=self.grid.y,
                            target_density=self.rho_target, agent_indices=self._idxs,
                            update_period=self.update_period, **values)
