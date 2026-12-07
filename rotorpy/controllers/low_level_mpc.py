"""Double-integrator tracking MPC ported from MATLAB's MPC helpers.

Rows are agents and columns are independent axes. control() returns commanded
acceleration and the number of agent-axes requiring a bounded solve; it never
integrates the plant. Drift is an additive position-velocity disturbance as in
MATLAB, not RotorPy's aerodynamic wind velocity.

The unconstrained law uses DARE plus finite backward Riccati recursion. The
box QP is solved as equivalent bounded least squares with SciPy BVLS (solver
tolerance 1e-12), followed by a projected-gradient optimality check. Numerical
agreement with MATLAB must be established using the saved parity fixtures.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional
import warnings

import numpy as np
from scipy.linalg import block_diag, solve_discrete_are, solve_triangular
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class MPCSettings:
    Q_x: float = 1.0
    Q_u: float = 3.5
    Nh: int = 10
    gamma: float = 1.0
    u_max: Optional[float] = None

    def __post_init__(self):
        for name in ('Q_x', 'Q_u', 'gamma'):
            _positive(getattr(self, name), name)
        if isinstance(self.Nh, bool) or not isinstance(self.Nh, Integral) or self.Nh < 1:
            raise ValueError('Nh must be a positive integer.')
        if self.u_max is not None:
            _positive(self.u_max, 'u_max')


def _positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a positive finite scalar.')


class LowLevelMPC:
    """Identical per-axis control problems with a shared precomputed design.

    P_seq[k] and K_seq[k] are the finite-horizon Riccati matrix and gain at
    predicted step k. Only K_seq[0] is applied in unconstrained operation.
    With bounds, last_sequence holds the optimized horizon, ordered by axis
    then agent to match MATLAB e_p(:). n_active counts columns whose initial
    unconstrained horizon exceeds a bound, matching low_level_mpc.m.
    """
    QP_TOL = 1e-12
    OPTIMALITY_TOL = 1e-7

    def __init__(self, dt, settings=None):
        _positive(dt, 'dt')
        self.settings = s = settings if settings is not None else MPCSettings()
        if not isinstance(s, MPCSettings):
            raise TypeError('settings must be MPCSettings.')
        self.dt = float(dt)
        if s.gamma < 1:
            warnings.warn('gamma < 1: the usual terminal-cost decrease condition is not established.',
                          RuntimeWarning, stacklevel=2)
        self.A = np.array([[1., dt], [0., 1.]])
        self.B = np.array([[0.5 * dt**2], [dt]])
        self.Q = np.diag([s.Q_x, 0.])
        self.R = np.array([[float(s.Q_u)]])
        self.P_inf = solve_discrete_are(self.A, self.B, self.Q, self.R)
        self.K_inf = np.linalg.solve(self.R + self.B.T @ self.P_inf @ self.B,
                                     self.B.T @ self.P_inf @ self.A)
        self.M = s.gamma * self.P_inf
        self.P_seq = np.empty((s.Nh + 1, 2, 2))
        self.K_seq = np.empty((s.Nh, 2))
        self.P_seq[s.Nh] = self.M
        for k in range(s.Nh - 1, -1, -1):
            p = self.P_seq[k + 1]
            gain = np.linalg.solve(self.R + self.B.T @ p @ self.B, self.B.T @ p @ self.A)
            self.K_seq[k] = gain[0]
            self.P_seq[k] = self.Q + self.A.T @ p @ self.A - self.A.T @ p @ self.B @ gain
        self.K = self.K_seq[0:1].copy()
        self.P0 = self.P_seq[0].copy()
        self.closed_loop_eig_abs = np.sort(np.abs(np.linalg.eigvals(self.A - self.B @ self.K)))
        self.rho_cl = float(self.closed_loop_eig_abs.max())
        if self.rho_cl >= 1:
            warnings.warn('The unconstrained discrete closed loop is not stable.',
                          RuntimeWarning, stacklevel=2)
        self.last = {}
        self.last_sequence = None
        if s.u_max is not None:
            self._condense()

    def _condense(self):
        s = self.settings
        self.Sx = np.zeros((2 * s.Nh, 2))
        self.Su = np.zeros((2 * s.Nh, s.Nh))
        for k in range(1, s.Nh + 1):
            self.Sx[2*k-2:2*k] = np.linalg.matrix_power(self.A, k)
            for j in range(k):
                self.Su[2*k-2:2*k, j:j+1] = np.linalg.matrix_power(self.A, k-1-j) @ self.B
        qbar = block_diag(*([self.Q] * (s.Nh - 1) + [self.M]))
        h = 2 * (self.Su.T @ qbar @ self.Su + s.Q_u * np.eye(s.Nh))
        self.H = (h + h.T) / 2
        self.F = 2 * self.Su.T @ qbar @ self.Sx
        self.lb = np.full((s.Nh, 1), -s.u_max)
        self.ub = np.full((s.Nh, 1), s.u_max)
        self.chol = np.linalg.cholesky(self.H)

    def control(self, pos, vel, p_ref, v_tgt, drift):
        """Return (acceleration, n_active) for finite arrays of shape (agents, axes).

        p_ref is the current moving position reference. v_tgt is its ground
        velocity; v_tgt - drift is the equilibrium velocity used in the error.
        The caller owns reference updates, feedback timing and plant integration.
        """
        p, v, pr, vt, d = [np.asarray(a, dtype=float) for a in (pos, vel, p_ref, v_tgt, drift)]
        if (p.ndim != 2 or 0 in p.shape
                or not all(a.shape == p.shape and np.all(np.isfinite(a)) for a in (p, v, pr, vt, d))):
            raise ValueError('All MPC inputs must be finite arrays with the same nonempty (agents, axes) shape.')
        ep, ev = p - pr, v - (vt - d)
        self.last = dict(e_p=ep.copy(), e_v=ev.copy())
        self.last_sequence = None
        if self.settings.u_max is None:
            return -self.K[0, 0] * ep - self.K[0, 1] * ev, 0

        z = np.vstack((ep.ravel(order='F'), ev.ravel(order='F')))
        f = self.F @ z
        unconstrained = -np.linalg.solve(self.H, f)
        sequence = unconstrained.copy()
        bound = self.settings.u_max
        active = np.any(np.abs(unconstrained) > bound, axis=0)
        for j in np.flatnonzero(active):
            # H = L L.T: min 0.5 U.T H U + f.T U equals min 0.5 ||L.T U - b||².
            b = solve_triangular(self.chol, -f[:, j], lower=True)
            result = lsq_linear(self.chol.T, b, bounds=(-bound, bound), method='bvls',
                                tol=self.QP_TOL, max_iter=max(100, 10 * self.settings.Nh))
            if not result.success or not np.all(np.isfinite(result.x)):
                raise RuntimeError(f'Bounded MPC solve failed for column {j}: {result.message}')
            sequence[:, j] = result.x

        if not np.all(np.isfinite(sequence)) or np.any(np.abs(sequence) > bound + 1e-12):
            raise RuntimeError('Bounded MPC produced a nonfinite or infeasible sequence.')
        grad = self.H @ sequence + f
        residual = sequence - np.clip(sequence - grad, -bound, bound)
        if np.any(np.max(np.abs(residual), axis=0)
                  > self.OPTIMALITY_TOL * (1 + np.max(np.abs(f), axis=0))):
            raise RuntimeError('Bounded MPC failed its projected-gradient optimality check.')
        self.last_sequence = sequence
        self.last.update(f=f, U_unc=unconstrained, active_mask=active.copy(), U_full=sequence)
        return sequence[0].reshape(p.shape, order='F').copy(), int(active.sum())
