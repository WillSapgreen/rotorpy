"""Unfiltered XY or XYZ references anchored to each new DOOT plan."""
import math

import torch


class BatchedRampReference:
    """p_ref(t) = measured plan position + (t - plan time) v_nom.

    In 2D mode altitude stays at its initial value. In 3D every axis follows the plan.
    Repeated delivery of the same plan must not reset the reference. This class
    generates setpoints only and does not integrate the vehicle or run MPC.
    """
    def __init__(self, init_pos, init_yaw=0.0, init_time=0.0,
                 yaw_mode='fixed', yaw_speed_eps=1e-3, dimensions=2):
        if type(dimensions) is not int or dimensions not in (2, 3):
            raise ValueError('dimensions must be 2 or 3.')
        self.dimensions = dimensions
        if init_pos.ndim != 2 or init_pos.shape[1] != 3 or len(init_pos) == 0:
            raise ValueError('init_pos must have shape (num_drones, 3).')
        if not torch.isfinite(init_pos).all():
            raise ValueError('Initial positions must be finite.')
        if yaw_mode not in ('fixed', 'velocity_heading'):
            raise ValueError('Unsupported yaw mode.')
        if not all(math.isfinite(v) for v in (init_yaw, init_time, yaw_speed_eps)) or yaw_speed_eps <= 0:
            raise ValueError('Yaw and time settings must be finite with positive yaw_speed_eps.')
        self.device = init_pos.device
        self.N = len(init_pos)
        self._anchor = init_pos.double().clone()
        self._velocity = torch.zeros_like(self._anchor)
        self._plan_time = torch.full((self.N,), float(init_time), device=self.device, dtype=torch.float64)
        self._plan_ids = torch.full((self.N,), -1, device=self.device, dtype=torch.long)
        self._last_t = self._plan_time.clone()
        self._yaw = torch.full_like(self._plan_time, float(init_yaw))
        self._yaw_mode = yaw_mode
        self._yaw_speed_eps = yaw_speed_eps

    def set_plan(self, *, plan_id, time, positions, velocity, idxs):
        ids = torch.as_tensor(idxs, device=self.device, dtype=torch.long).reshape(-1)
        if (ids.numel() == 0 or torch.any(ids < 0) or torch.any(ids >= self.N)
                or ids.unique().numel() != ids.numel()):
            raise ValueError('Plan indices must be distinct valid drone indices.')
        if not isinstance(plan_id, int) or isinstance(plan_id, bool) or plan_id < 0 or not math.isfinite(time):
            raise ValueError('Invalid plan identifier or time.')
        if torch.any(plan_id < self._plan_ids[ids]):
            raise ValueError('Plan identifiers moved backwards.')
        fresh = plan_id > self._plan_ids[ids]
        p, v = [torch.as_tensor(a, device=self.device, dtype=torch.float64)
                for a in (positions, velocity)]
        if p.shape != (len(ids), 3) or v.shape != p.shape or not torch.isfinite(p).all() or not torch.isfinite(v).all():
            raise ValueError('Plan positions and velocities must be finite arrays of shape (members, 3).')
        if self.dimensions == 2 and torch.any(v[:, 2] != 0):
            raise ValueError('Planar ramp reference requires zero vertical commands.')
        if not torch.any(fresh):
            return
        changed = ids[fresh]
        if torch.any(time < self._last_t[changed] - 1e-9):
            raise ValueError('New plan predates the current reference.')
        self._anchor[changed, :self.dimensions] = p[fresh, :self.dimensions]
        self._velocity[changed] = v[fresh]
        self._plan_time[changed] = time
        self._plan_ids[changed] = plan_id

    def update(self, t):
        times = torch.as_tensor(t, device=self.device, dtype=torch.float64).reshape(-1)
        if times.numel() == 1:
            times = times.expand(self.N)
        if times.shape != (self.N,) or not torch.isfinite(times).all():
            raise ValueError('Expected finite scalar or full-batch times.')
        if torch.any(self._plan_ids < 0):
            raise RuntimeError('Every drone needs an initial plan before updating the ramp.')
        if torch.any(times < self._last_t - 1e-9) or torch.any(times < self._plan_time - 1e-9):
            raise ValueError('Reference time moved backwards or precedes its plan.')
        elapsed = (times - self._plan_time).clamp(min=0)
        position = self._anchor + elapsed[:, None] * self._velocity
        dt = times - self._last_t
        yaw_dot = torch.zeros_like(self._yaw)
        if self._yaw_mode == 'velocity_heading':
            active = (torch.linalg.vector_norm(self._velocity[:, :2], dim=1) > self._yaw_speed_eps) & (dt > 0)
            desired = torch.atan2(self._velocity[:, 1], self._velocity[:, 0])
            delta = (desired - self._yaw + torch.pi) % (2 * torch.pi) - torch.pi
            yaw_dot[active] = delta[active] / dt[active]
            self._yaw[active] += delta[active]
        self._last_t = times.clone()
        zeros = torch.zeros_like(position)
        return dict(x=position, x_dot=self._velocity.clone(), x_ddot=zeros.clone(),
                    x_dddot=zeros.clone(), x_ddddot=zeros.clone(), yaw=self._yaw.clone(),
                    yaw_dot=yaw_dot, yaw_ddot=torch.zeros_like(yaw_dot))
