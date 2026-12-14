"""XY or XYZ MPC followed by SE(3) attitude/motor control."""
import math

import torch

from rotorpy.controllers.low_level_mpc import LowLevelMPC


class BatchedMPCTrackingControl:
    """Run MPC at dt and hold its acceleration between updates.

    Inputs and motor outputs follow BatchedSE3Control's interface. State velocity
    is RotorPy ground velocity. No aerodynamic wind is interpreted as MATLAB
    additive drift: this initial integration passes zero drift to the MPC.
    The attitude loop runs at every physics step. Only 2D mode uses altitude PD.
    """
    def __init__(self, attitude_controller, dt, settings=None, dimensions=2):
        if type(dimensions) is not int or dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3.")
        self.dimensions = dimensions
        self.attitude_controller = attitude_controller
        self.device = attitude_controller.device
        self.mpc = LowLevelMPC(dt, settings)
        self._acceleration = torch.zeros((len(attitude_controller.kp_pos), dimensions),
                                         device=self.device, dtype=torch.float64)
        self._origin = None
        self._next_time = None
        self._last_time = None
        self.solve_count = 0
        self.active_horizons = 0

    def update(self, t, states, flat_outputs, idxs=None):
        n = len(states['x'])
        if n != len(self._acceleration):
            raise ValueError('Controller and state batch sizes differ.')
        ids = (torch.arange(n, device=self.device) if idxs is None else
               torch.as_tensor(idxs, device=self.device, dtype=torch.long).reshape(-1))
        if self.dimensions == 2 and torch.any(flat_outputs["x_dot"][ids, 2] != 0):
            raise ValueError("Planar MPC requires zero vertical reference velocity.")
        times = torch.as_tensor(t, dtype=torch.float64, device=self.device).reshape(-1)
        if (times.numel() not in (1, n) or not torch.isfinite(times).all()
                or not torch.allclose(times, times[0].expand_as(times), atol=1e-9, rtol=0)):
            raise ValueError('MPC requires synchronized finite simulation times.')
        now = float(times[0])
        tolerance = 1e-9 * max(1., abs(now), self.mpc.dt)
        if self._last_time is not None and now < self._last_time - tolerance:
            raise ValueError('Controller time moved backwards; construct a new controller.')
        updated = torch.zeros(n, device=self.device, dtype=torch.float64)
        due = self._next_time is None or now >= self._next_time - tolerance
        if due and ids.numel():
            if self._next_time is not None and abs(now - self._next_time) > tolerance:
                raise ValueError('MPC update missed its scheduled time; align dt with the physics clock.')
            arrays = [value[ids, :self.dimensions].detach().cpu().numpy() for value in
                      (states['x'], states['v'], flat_outputs['x'], flat_outputs['x_dot'])]
            acceleration, n_active = self.mpc.control(*arrays, drift=arrays[0] * 0.)
            self._acceleration[ids] = torch.as_tensor(acceleration, device=self.device, dtype=torch.float64)
            updated[ids] = 1.
            self.solve_count += 1
            self.active_horizons += n_active
            if self._origin is None:
                self._origin = now
            slot = math.floor((now - self._origin + tolerance) / self.mpc.dt)
            self._next_time = self._origin + (slot + 1) * self.mpc.dt
        self._last_time = now

        se3 = self.attitude_controller
        net_acceleration = torch.zeros_like(states['x'], dtype=torch.float64)
        net_acceleration[:, :self.dimensions] = self._acceleration
        if self.dimensions == 2:
            net_acceleration[ids, 2] = (
                -se3.kp_pos[ids, 2] * (states['x'][ids, 2] - flat_outputs['x'][ids, 2])
                -se3.kd_pos[ids, 2] * (states['v'][ids, 2] - flat_outputs['x_dot'][ids, 2])
                + flat_outputs['x_ddot'][ids, 2])
        controls = se3.update(t, states, flat_outputs, idxs=ids, acceleration=net_acceleration)
        controls['mpc_acceleration'] = self._acceleration.clone()
        controls['mpc_updated'] = updated
        return controls
