"""Numerical invariants and RotorPy wiring; these are not MATLAB parity tests."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rotorpy.coordinators.wendland_doot import (
    DootSettings, Grid, WendlandDootPlanner, compute_kernels,
    compute_target_integrals, gmm_target, primal_dual, wendland_kernel,
)
from rotorpy.coordinators.wendland_doot_coordinator import WendlandDootCoordinator
from rotorpy.trajectories.velocity_reference import BatchedVelocityReference
from rotorpy.simulate import ExitStatus, simulate_batch
from rotorpy.world import World

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module('basic_usage_swarm')


@pytest.fixture
def grid():
    return Grid(np.linspace(-3, 3, 17), np.linspace(-2, 2, 13))


def test_kernel_support_and_spatial_derivative():
    positions = np.array([[0.0, 0.0], [0.4, -0.3], [3.0, 0.0]])
    settings = DootSettings(h_field=2.0)
    kernels = compute_kernels(positions, settings)
    assert kernels['K_field'][0, 2] == 0
    np.testing.assert_allclose(kernels['D_x'], -kernels['D_x'].T)
    np.testing.assert_allclose(kernels['D_y'], -kernels['D_y'].T)
    delta = positions[1] - positions[0]
    for axis, field in enumerate(('D_x', 'D_y')):
        offset = np.eye(2)[axis] * 1e-6
        plus = wendland_kernel(np.sum((delta + offset)**2), 2.0)[0]
        minus = wendland_kernel(np.sum((delta - offset)**2), 2.0)[0]
        np.testing.assert_allclose((plus - minus) / 2e-6, kernels[field][1, 0], rtol=1e-7)
    at_support, gradient = wendland_kernel(np.array([4.0, 9.0]), 2.0)
    np.testing.assert_array_equal(at_support, [0, 0])
    np.testing.assert_array_equal(gradient, [0, 0])


def test_matlab_grid_order_and_gmm_mass(grid):
    np.testing.assert_allclose(grid.points[:len(grid.y), 0], grid.x[0])
    np.testing.assert_allclose(grid.points[:len(grid.y), 1], grid.y)
    rho = gmm_target(grid, [[-0.4, 0.2], [1.0, -0.5]], [0.25, 0.5])
    assert np.all(rho >= 0)
    assert rho.sum() * grid.area == pytest.approx(1.0)
    with pytest.raises(ValueError):
        gmm_target(grid, [[0, 0]], [0, 1])


def test_grid_integrals_against_explicit_quadrature(grid):
    positions = np.array([[0.2, -0.1], [0.9, 0.4]])
    settings = DootSettings(h_agent=1.3, h_field=1.8)
    rho = gmm_target(grid, [[0.8, 0.1]], [0.3, 0.4])
    integral = compute_target_integrals(positions, rho, grid, settings)
    field = []
    agent = []
    for position in positions:
        d2 = np.sum((grid.points - position)**2, axis=1)
        field.append(wendland_kernel(d2, settings.h_field)[0])
        agent.append(wendland_kernel(d2, settings.h_agent)[0])
    for j in range(len(positions)):
        assert integral['target_ag'][j] == pytest.approx(sum(field[j] * rho) * grid.area)
        for i in range(len(positions)):
            assert integral['agents_ag'][j, i] == pytest.approx(sum(field[j] * agent[i]) * grid.area)
            assert integral['K_reg'][j, i] == pytest.approx(sum(field[j] * field[i]) * grid.area)


def test_first_primal_step_and_dual_projection(grid):
    pos = np.array([[0.0, 0.0], [0.5, 0.2]])
    settings = DootSettings(pd_iters=1, etap=0.07)
    kernels = compute_kernels(pos, settings)
    integral = compute_target_integrals(pos, gmm_target(grid, [[1, 0]], [0.3, 0.3]), grid, settings)
    # With zero initial coefficients the first update is exactly clipped mismatch.
    alpha, lam = primal_dual(kernels, integral, np.array([3.0, -0.4]), settings,
                             np.zeros(2), np.zeros(2))
    np.testing.assert_allclose(alpha, [0.07, -0.028], atol=1e-14)
    np.testing.assert_array_equal(lam, [0, 0])


@pytest.mark.parametrize('terminal', ['l2', 'kl'])
def test_planner_is_equivariant_to_agent_order(grid, terminal):
    pos = np.array([[-0.5, 0.0], [0.3, -0.4], [1.0, 0.1], [0.1, 0.6]])
    permutation = [2, 0, 3, 1]
    rho = gmm_target(grid, [[0.6, 0.4]], [0.4, 0.4])
    settings = DootSettings(terminal=terminal, pd_iters=15)
    first = WendlandDootPlanner(grid, settings)
    second = WendlandDootPlanner(grid, settings)
    # A second call exercises retained alpha/lambda rather than just initialization.
    for _ in range(2):
        velocity = first.step(pos, rho)
        shuffled = second.step(pos[permutation], rho)
        np.testing.assert_allclose(shuffled, velocity[permutation], rtol=1e-10, atol=1e-12)
        assert np.all(first.lam >= 0)
        assert np.isfinite(first.last['constraint_violation'])


def test_coordinator_holds_commands_and_preserves_device(grid, tmp_path):
    coord = WendlandDootCoordinator(grid=grid, rho_target=np.ones(grid.shape),
                                    idxs=[3, 7], update_period=0.2)
    seen = []
    def plan(pos, rho):
        seen.append(pos.copy())
        coord.planner.alpha = np.zeros(2)
        coord.planner.lam = np.zeros(2)
        coord.planner.last = {'max_speed': 0.4, 'constraint_violation': 0.0}
        return np.full((2, 2), len(seen) / 10)
    coord.planner.step = plan
    states = [{'x': torch.tensor([0.0, 0.0, 1.0])},
              {'x': torch.tensor([1.0, 0.0, 1.0])}]
    coord.step(0.0, states)
    initial = coord.get_vel_cmds().clone()
    states[0]['x'][0] = 0.5
    for t in (0.0, 0.01, 0.1, 0.19):
        coord.step(t, states)
        torch.testing.assert_close(coord.get_vel_cmds(), initial)
    assert len(seen) == 1
    coord.step(0.2, states)
    coord.step(0.2, states)
    assert len(seen) == 2
    assert seen[-1][0, 0] == 0.5
    assert coord.get_vel_cmds().dtype == torch.float64
    np.testing.assert_array_equal(coord.get_indices(), [3, 7])
    torch.testing.assert_close(coord.get_vel_cmds()[:, 2], torch.zeros(2, dtype=torch.float64))
    assert not torch.equal(coord.get_vel_cmds(), initial)
    with pytest.raises(ValueError, match='backwards'):
        coord.step(0.1, states)
    coord.save_diagnostics(tmp_path / 'plans.npz')
    with np.load(tmp_path / 'plans.npz') as log:
        np.testing.assert_allclose(log['time'], [0.0, 0.2])
        assert log['positions'].shape == (2, 2, 2)
        assert log['alpha'].shape == (2, 2)
        assert log['target_density'].sum() * grid.area == pytest.approx(1.0)


def test_wendland_factory_and_target_sample_independence(demo):
    args = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_wendland.yaml'),
                            '--num-vehicles', '2'])
    config = args.settings
    config['doot']['wendland'].update(grid_resolution=13, pd_iters=2)
    world = World.empty([-3, 3, -3, 3, -1, 3])
    means = np.array([[0.5, 0.0], [-0.5, 0.0]])
    first = demo.build_doot_coordinator(config, world, means, torch.zeros(4, 3))
    second = demo.build_doot_coordinator(config, world, means, torch.ones(9, 3))
    assert isinstance(first, WendlandDootCoordinator)
    np.testing.assert_array_equal(first.rho_target, second.rho_target)
    assert config['doot']['update_period'] == 0.85
    legacy = demo.parse_args([]).settings
    old = demo.build_doot_coordinator(legacy, world, means, torch.zeros(4, 3))
    assert isinstance(old, demo.BatchedDootCbfCoordinator)


@pytest.mark.parametrize('extra', [
    'cbf:\n  enabled: true\n',
    'doot:\n  algorithm: wendland\n  update_period: 0.085\n',
    'doot:\n  algorithm: wendland\n  wendland:\n    pd_iters: 0\n',
])
def test_invalid_wendland_combinations(demo, tmp_path, extra):
    # 0.085 s cannot be scheduled exactly on the default 100 Hz physics clock.
    config = tmp_path / 'bad.yaml'
    if extra.startswith('cbf'):
        extra = 'doot:\n  algorithm: wendland\n' + extra
    config.write_text(extra)
    with pytest.raises(SystemExit):
        demo.parse_args(['--config', str(config)])


def test_coordinator_runs_inside_simulate_batch(grid):
    n = 2
    x = torch.tensor([[-0.3, 0.0, 1.0], [0.3, 0.0, 1.0]], dtype=torch.float64)
    state = {'x': x, 'v': torch.zeros_like(x), 'w': torch.zeros_like(x),
             'wind': torch.zeros_like(x),
             'q': torch.tensor([[0., 0., 0., 1.]]).double().repeat(n, 1)}
    vehicle = SimpleNamespace(num_drones=n, statedot=lambda *args: {},
                               step=lambda s, u, dt, idxs: {k: v.clone() for k, v in s.items()})
    controller = SimpleNamespace(update=lambda *args, **kwargs: {'cmd_motor_speeds': torch.zeros(n, 4)})
    imu = SimpleNamespace(measurement=lambda *args, **kwargs: {'accel': torch.zeros(n, 3)})
    wind = SimpleNamespace(update=lambda *args: torch.zeros_like(x))
    reference = BatchedVelocityReference(init_pos=x)
    coord = WendlandDootCoordinator(grid=grid, rho_target=gmm_target(grid, [[0.8, 0]], [0.4, 0.4]),
                                    idxs=[0, 1], update_period=0.02, settings=DootSettings(pd_iters=2))
    result = simulate_batch(None, state, vehicle, controller, reference, wind, imu,
                            t_final=0.04, t_step=0.01, safety_margin=0.25, terminate=False,
                            check_collisions=False, coordinators=[coord])
    assert list(result[8]) == [ExitStatus.TIMEOUT] * n
    np.testing.assert_allclose([row['time'] for row in coord.history], [0, 0.02, 0.04])
    assert result[3]['x'].shape[1:] == (n, 3)
    assert np.isfinite(result[3]['x']).all()


def grid3d():
    return Grid(np.linspace(-2, 2, 13), np.linspace(-2, 2, 11), np.linspace(-1, 3, 9))


def tetrahedron():
    return np.array([[0., 0., 0.5], [0.4, 0., 0.6], [0., 0.4, 0.7], [0.1, 0.1, 1.]])


def test_volume_kernel_unit_mass_and_all_spatial_derivatives():
    # Gauss-Legendre integrates the degree-seven radial polynomial exactly.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    h = 1.7
    r = (nodes + 1) * h / 2
    values, _ = wendland_kernel(r*r, h, dimensions=3)
    mass = np.sum(weights * 4*np.pi*r*r * values) * h / 2
    assert mass == pytest.approx(1., abs=1e-13)
    pos = tetrahedron()
    kernel = compute_kernels(pos, DootSettings(h_field=h))
    delta = pos[1] - pos[2]
    for axis, name in enumerate(('D_x', 'D_y', 'D_z')):
        eps = np.eye(3)[axis] * 1e-6
        plus = wendland_kernel(np.sum((delta + eps)**2), h, 3)[0]
        minus = wendland_kernel(np.sum((delta - eps)**2), h, 3)[0]
        assert (plus-minus)/2e-6 == pytest.approx(kernel[name][1, 2], abs=1e-9)
        np.testing.assert_allclose(kernel[name], -kernel[name].T)
    k, d = wendland_kernel([h*h, 4*h*h], h, 3)
    np.testing.assert_array_equal(k, 0.)
    np.testing.assert_array_equal(d, 0.)


@pytest.mark.parametrize('terminal', ['l2', 'kl'])
def test_volume_grid_order_interpolation_and_chunked_integrals(terminal):
    grid = grid3d()
    pos = tetrahedron()
    rho = gmm_target(grid, [[0.4, 0.5, 1.3]], [0.3, 0.4, 0.2])
    assert grid.shape == (11, 13, 9)
    assert grid.dimensions == 3
    assert rho.sum() * grid.cell_volume == pytest.approx(1.)
    np.testing.assert_allclose(grid.points[:len(grid.y), 1], grid.y)
    np.testing.assert_allclose(grid.points[:len(grid.y), 2], grid.z[0])
    settings = dict(terminal=terminal, h_agent=1.3, h_field=1.8)
    full = compute_target_integrals(pos, rho, grid, DootSettings(**settings))
    chunked = compute_target_integrals(pos, rho, grid, DootSettings(**settings, integral_chunk_size=17))
    for key in full:
        np.testing.assert_allclose(chunked[key], full[key], rtol=1e-12, atol=1e-14)
    if terminal == 'kl':
        # An affine density isolates coordinate/reshape order in the interpolator.
        affine = 10 + grid.points @ np.array([1., 2., 3.])
        integral = compute_target_integrals(pos, affine, grid, DootSettings(terminal='kl'))
        np.testing.assert_allclose(integral['rho_target_at_agents'], 10 + pos @ [1., 2., 3.])


def test_vertical_gradient_enters_dual_constraint_and_primal_update():
    kernels = dict(D_x=np.zeros((2, 2)), D_y=np.zeros((2, 2)), D_z=np.eye(2)*2)
    settings = DootSettings(pd_iters=1, etap=0.1, etad=0.25, epsilon_reg=0., delta_ridge=0.)
    a, lam = primal_dual(kernels, {'K_reg': np.zeros((2, 2))}, np.zeros(2),
                         settings, np.ones(2), np.zeros(2))
    np.testing.assert_allclose(lam, 0.75)
    np.testing.assert_allclose(a, 0.9)


@pytest.mark.parametrize('terminal', ['l2', 'kl'])
def test_3d_planner_and_coordinator_produce_vertical_velocity(terminal, tmp_path):
    grid = grid3d()
    pos = tetrahedron()
    coord = WendlandDootCoordinator(
        grid=grid, rho_target=gmm_target(grid, [[0.4, 0.5, 1.3]], [0.3, 0.4, 0.2]),
        idxs=np.arange(4), settings=DootSettings(terminal=terminal, pd_iters=5))
    coord.step(0., [{'x': row} for row in pos])
    command = coord.get_vel_cmds().numpy().copy()
    assert np.max(np.abs(command[:, 2])) > 1e-8
    np.testing.assert_allclose(command, coord.history[0]['velocity'])
    np.testing.assert_allclose(coord.get_plan()['positions'], pos)
    coord.step(0.01, [{'x': row + 0.1} for row in pos])
    np.testing.assert_array_equal(coord.get_vel_cmds(), command)
    coord.save_diagnostics(tmp_path / '3d.npz')
    with np.load(tmp_path / '3d.npz') as data:
        assert data['positions'].shape == (1, 4, 3)
        np.testing.assert_array_equal(data['grid_z'], grid.z)
        assert data['dimensions'] == 3


def test_3d_planner_warns_for_coplanar_bases_without_switching_dimensions():
    grid = grid3d()
    pos = tetrahedron()
    pos[:, 2] = 1.
    planner = WendlandDootPlanner(grid, DootSettings(pd_iters=2))
    with pytest.warns(RuntimeWarning, match='affine span'):
        velocity = planner.step(pos, gmm_target(grid, [[0., 0., 2.]], [0.3]*3))
    assert velocity.shape == (4, 3)
    assert planner.grid.dimensions == 3
    np.testing.assert_array_equal(velocity[:, 2], 0.)


def test_3d_planner_is_equivariant_under_axis_permutation():
    grid = Grid(*[np.linspace(-2, 2, 11)]*3)
    pos = tetrahedron()
    means = np.array([[0.4, 0.5, 1.3]])
    variance = np.array([0.3, 0.4, 0.2])
    permutation = [2, 0, 1]
    settings = DootSettings(pd_iters=5)
    first = WendlandDootPlanner(grid, settings).step(pos, gmm_target(grid, means, variance))
    second = WendlandDootPlanner(grid, settings).step(
        pos[:, permutation], gmm_target(grid, means[:, permutation], variance[permutation]))
    np.testing.assert_allclose(second, first[:, permutation], rtol=1e-11, atol=1e-13)


def test_unnormalized_density_retains_grid_mass():
    from rotorpy.coordinators.wendland_doot import agent_density
    grid = grid3d()
    inside = agent_density([[0, 0, 1]], grid, 0.8, normalize=False)
    mixed = agent_density([[0, 0, 1], [20, 20, 20]], grid, 0.8, normalize=False)
    np.testing.assert_allclose(mixed, inside / 2)


def test_original_matlab_fixture_loads_without_python_chunk_setting(monkeypatch, tmp_path, grid):
    from scipy.io import savemat
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'matlab_parity'))
    fixtures = importlib.import_module('parity_fixtures')
    runner = importlib.import_module('parity_python')
    raw = fixtures.fixture('old', grid, [[0., 0.], [0.4, 0.2]],
                           gmm_target(grid, [[0.5, 0.2]], [0.3, 0.4]), DootSettings(pd_iters=2))
    del raw['integral_chunk_size']
    path = tmp_path / 'old.mat'
    savemat(path, raw)
    loaded = runner.load_fixture(path)
    assert loaded['settings'].integral_chunk_size == 10000
    assert runner.run(loaded)['velocity_seq'].shape == (1, 2, 2)


def test_matlab_replay_rejects_volumetric_logs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'matlab_parity'))
    fixtures = importlib.import_module('parity_fixtures')
    path = tmp_path / '3d.npz'
    np.savez(path, positions=tetrahedron()[None], grid_z=np.linspace(0, 2, 3))
    with pytest.raises(ValueError, match='2D only'):
        fixtures.replay_fixture(path, None)
