"""NumPy float64 implementation of DOOT2-MPC's Wendland planner.

Based on main_w_final.m, computeKernels_w.m, computeTargetint_w.m and
primal_dual_2.m. The original 2D implementation passed the MATLAB parity fixtures.
The 3D extension uses volume quadrature and a volume-normalized C2 kernel.

Grid vectors use MATLAB column-major ordering. The finite-iteration solver
reports constraint residuals rather than claiming exact feasibility.
"""
from dataclasses import dataclass

import warnings

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Grid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray = None

    def __post_init__(self):
        for name in (("x", "y") if self.z is None else ("x", "y", "z")):
            a = np.asarray(getattr(self, name), dtype=float)
            if (a.ndim != 1 or len(a) < 2 or not np.all(np.isfinite(a))
                    or np.any(np.diff(a) <= 0)
                    or not np.allclose(np.diff(a), a[1] - a[0], atol=1e-12, rtol=0)):
                raise ValueError("Grid axes must be finite, increasing and uniformly spaced.")
            object.__setattr__(self, name, a)

    @property
    def shape(self):
        return (len(self.y), len(self.x)) + (() if self.z is None else (len(self.z),))

    @property
    def dimensions(self):
        return 2 if self.z is None else 3

    @property
    def axes(self):
        return (self.x, self.y) if self.z is None else (self.x, self.y, self.z)

    @property
    def cell_volume(self):
        return float(np.prod([axis[1] - axis[0] for axis in self.axes]))

    @property
    def area(self):
        """Compatibility alias for the 2D quadrature measure."""
        return self.cell_volume

    @property
    def points(self):
        meshes = np.meshgrid(*self.axes, indexing="xy")
        return np.column_stack([a.ravel(order="F") for a in meshes])

    def normalize(self, density):
        a = np.asarray(density, dtype=float).reshape(-1, order="F")
        if a.size != np.prod(self.shape) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("Density must be a finite, nonnegative field on this grid.")
        mass = a.sum() * self.area
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Density has zero mass on the evaluation grid.")
        return a / mass


@dataclass(frozen=True)
class DootSettings:
    h_agent: float = 2.0
    h_field: float = 2.0
    pd_iters: int = 500
    etap: float = 0.05
    etad: float = 0.25
    delta_ridge: float = 0.004
    terminal: str = "l2"
    epsilon_reg: float = 0.15
    kappa: float = 0.2
    kl_floor: float = 1e-6
    integral_chunk_size: int = 10000

    def __post_init__(self):
        positive = (self.h_agent, self.h_field, self.etap, self.etad, self.kappa, self.kl_floor)
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError("Bandwidths, step sizes, kappa and kl_floor must be positive.")
        if type(self.integral_chunk_size) is not int or self.integral_chunk_size < 1:
            raise ValueError("integral_chunk_size must be a positive integer.")
        if type(self.pd_iters) is not int or self.pd_iters < 1:
            raise ValueError("pd_iters must be a positive integer.")
        if (not np.all(np.isfinite([self.epsilon_reg, self.delta_ridge]))
                or min(self.epsilon_reg, self.delta_ridge) < 0):
            raise ValueError("Regularization weights must be nonnegative.")
        if self.terminal not in ("l2", "kl"):
            raise ValueError("terminal must be l2 or kl.")


def positions_nd(pos, dimensions=None):
    p = np.asarray(pos, dtype=float)
    allowed = (2, 3) if dimensions is None else (dimensions,)
    if p.ndim != 2 or p.shape[1] not in allowed or len(p) == 0 or not np.all(np.isfinite(p)):
        raise ValueError(f"Expected finite positions with coordinate count in {allowed}.")
    return p


def positions2d(pos):
    return positions_nd(pos, 2)


def wendland_kernel(sq_dists, h, dimensions=2):
    """Return the unit-mass C2 kernel and Dfac with grad K(x) = Dfac * x."""
    if dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3.")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive.")
    r = np.sqrt(np.maximum(np.asarray(sq_dists, dtype=float), 0)) / h
    q = np.maximum(1 - r, 0)
    if dimensions == 2:
        return 7 / (np.pi * h**2) * q**4 * (4*r + 1), -140 / (np.pi * h**4) * q**3
    # Integral_0^1 r^2 (1-r)^4 (4r+1) dr = 1/42; multiply by 4*pi*h^3.
    return 21 / (2*np.pi*h**3) * q**4 * (4*r + 1), -210 / (np.pi*h**5) * q**3


def star_target(grid, phase, r0=3.5, amplitude=1.25, petals=5, sigma=1.5):
    if grid.dimensions != 2:
        raise ValueError("The star target is planar; use a volumetric target for 3D.")
    if sigma <= 0 or petals < 1:
        raise ValueError("sigma and petals must be positive.")
    p = grid.points
    radius = r0 + amplitude * np.cos(petals * (np.arctan2(p[:, 1], p[:, 0]) - phase))
    return grid.normalize(np.exp(-(np.linalg.norm(p, axis=1) - radius)**2 / (2*sigma**2)))


def gmm_target(grid, means, variance):
    """Equal-weight GMM density normalized on the finite world grid.

    Uses the same component means and diagonal covariance as the example's
    rejection-sampled targets. Grid quadrature approximates that conditioning.
    Display samples do not determine this density.
    """
    means = positions_nd(means, grid.dimensions)
    variance = np.asarray(variance, dtype=float)
    if variance.shape != (grid.dimensions,) or not np.all(np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError("GMM variance must contain one positive finite value per coordinate.")
    offsets = grid.points[:, None, :] - means[None, :, :]
    exponent = -0.5 * np.sum(offsets**2 / variance, axis=2)
    # A common scale cancels in normalization and avoids underflow far from means.
    exponent -= exponent.max()
    density = np.exp(exponent).mean(axis=1)
    return grid.normalize(density)


def compute_kernels(pos, settings):
    p = positions_nd(pos)
    dimensions = p.shape[1]
    diff = p[:, None, :] - p[None, :, :]
    d2 = np.sum(diff**2, axis=2)
    ka, _ = wendland_kernel(d2, settings.h_agent, dimensions)
    kf, factor = wendland_kernel(d2, settings.h_field, dimensions)
    out = dict(K_agent=ka, K_field=kf, D_x=factor*diff[:, :, 0], D_y=factor*diff[:, :, 1])
    if dimensions == 3:
        out["D_z"] = factor * diff[:, :, 2]
    return out


def compute_target_integrals(pos, rho_target, grid, settings):
    p = positions_nd(pos, grid.dimensions)
    rho = np.asarray(rho_target, dtype=float).reshape(-1, order="F")
    if rho.size != np.prod(grid.shape) or np.any(rho < 0) or not np.all(np.isfinite(rho)):
        raise ValueError("Invalid target grid density.")
    points = grid.points
    out = dict(agents_ag=np.zeros((len(p), len(p))), target_ag=np.zeros(len(p)))
    if settings.terminal == "l2":
        out["K_reg"] = np.zeros((len(p), len(p)))
    for first in range(0, len(points), settings.integral_chunk_size):
        last = first + settings.integral_chunk_size
        d2 = cdist(points[first:last], p, metric="sqeuclidean")
        ka, _ = wendland_kernel(d2, settings.h_agent, grid.dimensions)
        kf, _ = wendland_kernel(d2, settings.h_field, grid.dimensions)
        out["agents_ag"] += (kf.T @ ka) * grid.cell_volume
        out["target_ag"] += kf.T @ (rho[first:last] * grid.cell_volume)
        if settings.terminal == "l2":
            out["K_reg"] += (kf.T @ kf) * grid.cell_volume
    if settings.terminal == "kl":
        order = [1, 0] if grid.dimensions == 2 else [1, 0, 2]
        interp = RegularGridInterpolator(tuple(grid.axes[i] for i in order),
                                         rho.reshape(grid.shape, order="F"),
                                         bounds_error=False, fill_value=0.0)
        out["rho_target_at_agents"] = interp(p[:, order])
    return out


def primal_dual(kernels, integral, w, settings, alpha, lam):
    a = np.asarray(alpha, dtype=float).reshape(-1).copy()
    l = np.asarray(lam, dtype=float).reshape(-1).copy()
    n = len(a)
    dx, dy = kernels["D_x"], kernels["D_y"]
    if settings.terminal == "kl":
        density = kernels["K_agent"].sum(axis=1) / n
        density = np.maximum(density, max(np.finfo(float).eps, 1e-12*density.max()))
        rho_s = integral["rho_target_at_agents"]
        rho_f = np.maximum(rho_s, settings.kl_floor * max(rho_s.max(), np.finfo(float).eps))
    for _ in range(settings.pd_iters):
        vx, vy = dx @ a, dy @ a
        speed_sq = vx**2 + vy**2
        if "D_z" in kernels:
            vz = kernels["D_z"] @ a
            speed_sq += vz**2
        l = np.maximum(0, l + settings.etad * (speed_sq - 1))
        if settings.terminal == "l2":
            reg = settings.epsilon_reg * (integral["K_reg"] @ a)
        else:
            z = kernels["K_field"] @ a / settings.kappa
            safe_exp = np.exp(np.minimum(z, 30)) * (1 + np.maximum(z - 30, 0))
            rho_t = rho_f * safe_exp
            reg = integral["agents_ag"] @ (rho_t / density / n) - integral["target_ag"]
        grad = w - dx.T @ (l*vx) - dy.T @ (l*vy) - reg - settings.delta_ridge*a
        if "D_z" in kernels:
            grad -= kernels["D_z"].T @ (l*vz)
        a += settings.etap * np.clip(grad, -1, 1)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(l)):
        raise FloatingPointError("Nonfinite primal-dual state; inspect parameters and intermediate arrays.")
    return a, l


class WendlandDootPlanner:
    def __init__(self, grid, settings=None):
        self.grid = grid
        self.settings = settings or DootSettings()
        self.alpha = None
        self.lam = None
        self.last = {}
        self._warned_degenerate = False

    def step(self, pos, rho_target):
        p = positions_nd(pos, self.grid.dimensions)
        if (self.grid.dimensions == 3 and not self._warned_degenerate
                and np.linalg.matrix_rank(p - p.mean(axis=0)) < 3):
            warnings.warn("3D agent-centered radial bases cannot generate velocity normal to "
                          "the agents' affine span; use a volumetric initial distribution.",
                          RuntimeWarning, stacklevel=2)
            self._warned_degenerate = True
        if self.alpha is None:
            self.alpha = np.zeros(len(p))
            self.lam = np.zeros(len(p))
        elif len(self.alpha) != len(p):
            raise ValueError("Agent count changed; construct a new coordinator.")
        kernels = compute_kernels(p, self.settings)
        integral = compute_target_integrals(p, rho_target, self.grid, self.settings)
        w = integral["agents_ag"].sum(axis=1) / len(p) - integral["target_ag"]
        self.alpha, self.lam = primal_dual(kernels, integral, w, self.settings, self.alpha, self.lam)
        velocity = -np.column_stack((kernels["D_x"] @ self.alpha, kernels["D_y"] @ self.alpha))
        if self.grid.dimensions == 3:
            velocity = np.column_stack((velocity, -kernels["D_z"] @ self.alpha))
        self.last = dict(kernels=kernels, integral=integral, w=w,
                         max_speed=float(np.linalg.norm(velocity, axis=1).max()),
                         constraint_violation=float(np.maximum(
                             np.sum(velocity**2, axis=1) - 1.0, 0.0).max()))
        return velocity


def agent_density(pos, grid, h, chunk_size=1000, normalize=True):
    """Use normalize=False to retain the mass captured by the finite grid."""
    p = positions_nd(pos, grid.dimensions)
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    points = grid.points
    rho = np.empty(len(points))
    for first in range(0, len(points), chunk_size):
        k, _ = wendland_kernel(cdist(points[first:first+chunk_size], p, "sqeuclidean"), h, grid.dimensions)
        rho[first:first+chunk_size] = k.mean(axis=1)
    return grid.normalize(rho) if normalize else rho
