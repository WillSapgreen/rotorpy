"""MPC scheduling and RotorPy integration checks; not MATLAB parity tests."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rotorpy.controllers.low_level_mpc import MPCSettings
from rotorpy.controllers.mpc_tracking_control import BatchedMPCTrackingControl
from rotorpy.controllers.quadrotor_control import BatchedSE3Control
from rotorpy.coordinators.wendland_doot import DootSettings, Grid, gmm_target
from rotorpy.coordinators.wendland_doot_coordinator import WendlandDootCoordinator
from rotorpy.simulate import ExitStatus, simulate_batch
from rotorpy.trajectories.ramp_reference import BatchedRampReference
from rotorpy.trajectories.velocity_reference import BatchedVelocityReference
from rotorpy.vehicles.crazyflie_params import quad_params
from rotorpy.vehicles.multirotor import BatchedMultirotor, BatchedMultirotorParams

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))]


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module('basic_usage_swarm')


def setup(device='cpu', dt=0.02, settings=None, dimensions=2):
    device = torch.device(device)
    x = torch.tensor([[-0.3, 0., 1.], [0.3, 0., 1.]], device=device, dtype=torch.float64)
    device = x.device  # Resolve cuda to its concrete index for constructor checks.
    state = dict(x=x, v=torch.zeros_like(x), w=torch.zeros_like(x), wind=torch.zeros_like(x),
                 q=torch.tensor([[0., 0., 0., 1.]], device=device).double().repeat(2, 1),
                 rotor_speeds=torch.full((2, 4), 1788.53, device=device, dtype=torch.float64))
    params = BatchedMultirotorParams([quad_params] * 2, 2, device)
    se3 = BatchedSE3Control(params, 2, device)
    controller = BatchedMPCTrackingControl(se3, dt, settings, dimensions=dimensions)
    reference = BatchedRampReference(x, yaw_mode='fixed', dimensions=dimensions)
    return state, params, se3, controller, reference


def plan(reference, state, plan_id=0, time=0., speed=0.2):
    velocity = torch.zeros_like(state['x'])
    velocity[:, 0] = speed
    reference.set_plan(plan_id=plan_id, time=time, positions=state['x'],
                       velocity=velocity, idxs=[0, 1])


@pytest.mark.parametrize('device', DEVICES)
def test_ramp_reanchors_only_on_new_plan_and_holds_altitude(device):
    state, _, _, _, reference = setup(device)
    initial = state['x'].clone()
    plan(reference, state)
    torch.testing.assert_close(reference.update(0.)['x'], initial)
    at_half = reference.update(0.5)
    expected = initial.clone()
    expected[:, 0] += 0.1
    torch.testing.assert_close(at_half['x'], expected)
    # Even a repeated command needs a new anchor when the planner replans.
    state['x'][:, 0] += 0.4
    state['x'][:, 2] -= 0.1
    plan(reference, state, plan_id=0)  # Duplicate delivery must do nothing.
    torch.testing.assert_close(reference.update(0.5)['x'], expected)
    plan(reference, state, plan_id=1, time=0.5)
    reset = reference.update(0.5)['x']
    torch.testing.assert_close(reset[:, :2], state['x'][:, :2])
    torch.testing.assert_close(reset[:, 2], initial[:, 2])
    with pytest.raises(ValueError, match='backwards'):
        reference.update(0.4)


@pytest.mark.parametrize('device', DEVICES)
def test_mpc_holds_acceleration_and_uses_fresh_feedback(device):
    state, _, _, controller, reference = setup(device, dt=0.05)
    plan(reference, state)
    calls = []
    original = controller.mpc.control
    def spy(*args, **kwargs):
        calls.append([a.copy() for a in args])
        return original(*args, **kwargs)
    controller.mpc.control = spy
    first = controller.update(0., state, reference.update(0.))
    state['x'][:, 0] += 0.03
    state['v'][:, 0] += 0.04
    held = controller.update(0.01, state, reference.update(0.01))
    torch.testing.assert_close(held['mpc_acceleration'], first['mpc_acceleration'])
    assert held['mpc_updated'].sum() == 0
    controller.update(0.05, state, reference.update(0.05))
    assert len(calls) == 2
    np.testing.assert_allclose(calls[-1][0], state['x'][:, :2].cpu())
    np.testing.assert_allclose(calls[-1][1], state['v'][:, :2].cpu())
    controller.update(0.05, state, reference.update(0.05))
    assert len(calls) == 2
    with pytest.raises(ValueError, match='scheduled'):
        controller.update(0.11, state, reference.update(0.11))


def test_acceleration_path_matches_se3_force_and_bypasses_xy_feedback():
    state, _, se3, controller, reference = setup()
    plan(reference, state)
    flat = reference.update(0.)
    flat['x'][:, 0] += 0.2
    net = -se3.kp_pos * (state['x'] - flat['x']) - se3.kd_pos * (state['v'] - flat['x_dot'])
    usual = se3.update(0., state, flat)
    explicit = se3.update(0., state, flat, acceleration=net)
    for key in ('cmd_motor_speeds', 'cmd_q', 'cmd_moment', 'cmd_acc'):
        torch.testing.assert_close(explicit[key], usual[key])
    state['x'][:, 2] -= 0.1
    before = controller.update(0., state, flat)
    se3.kp_pos[:, :2] *= 100
    se3.kd_pos[:, :2] *= 100
    after = controller.update(0., state, flat)
    torch.testing.assert_close(before['cmd_motor_speeds'], after['cmd_motor_speeds'])
    torch.testing.assert_close(after['cmd_acc'][:, :2], after['mpc_acceleration'])
    torch.testing.assert_close(after['cmd_acc'][:, 2],
                               se3.params.g + 0.1 * se3.kp_pos[:, 2])


@pytest.mark.parametrize('device', DEVICES)
def test_bounded_mpc_skips_stopped_agent_feedback(device):
    state, _, _, controller, reference = setup(device, settings=MPCSettings(u_max=0.01))
    plan(reference, state, speed=1.)
    flat = reference.update(0.)
    for value in state.values():
        value[0] = float('nan')
    control = controller.update(0., state, flat, idxs=np.array([1]))
    assert torch.isfinite(control['cmd_motor_speeds']).all()
    assert torch.all(control['mpc_acceleration'][1].abs() <= 0.01 + 1e-12)
    assert control['mpc_updated'].tolist() == [0., 1.]
    assert controller.active_horizons > 0
    torch.testing.assert_close(control['cmd_motor_speeds'][0], torch.zeros(4, device=device).double())


def coordinator(device='cpu', period=0.04):
    grid = Grid(np.linspace(-2, 2, 13), np.linspace(-2, 2, 13))
    return WendlandDootCoordinator(grid=grid, rho_target=gmm_target(grid, [[0.6, 0.]], [0.4, 0.4]),
                                   idxs=[0, 1], update_period=period, device=device,
                                   settings=DootSettings(pd_iters=2))


def run_sim(state, vehicle, controller, reference, coord):
    imu = SimpleNamespace(measurement=lambda *args, **kwargs: {'accel': torch.zeros_like(state['x'])})
    wind = SimpleNamespace(update=lambda *args: torch.zeros_like(state['x']))
    return simulate_batch(None, state, vehicle, controller, reference, wind, imu,
                          t_final=0.08, t_step=0.01, safety_margin=0.25, terminate=False,
                          check_collisions=False, coordinators=[coord])


def test_simulator_delivers_unchanged_velocity_as_a_new_plan(demo, tmp_path):
    state, _, _, controller, reference = setup()
    coord = coordinator()
    def constant_plan(positions, density):
        coord.planner.alpha = np.zeros(2)
        coord.planner.lam = np.zeros(2)
        coord.planner.last = dict(max_speed=0.2, constraint_violation=0.)
        return np.tile([0.2, 0.], (2, 1))
    coord.planner.step = constant_plan
    # Deterministic translating plant makes each planning anchor distinguishable.
    def step(s, u, dt, idxs):
        next_state = {key: value.clone() for key, value in s.items()}
        next_state['x'][idxs, 0] += dt
        return next_state
    vehicle = SimpleNamespace(num_drones=2, statedot=lambda *args: {}, step=step)
    result = run_sim(state, vehicle, controller, reference, coord)
    times, states, controls, flats = result[:4]
    np.testing.assert_allclose([row['time'] for row in coord.history], [0., 0.04, 0.08])
    for t in (0., 0.04, 0.08):
        k = np.flatnonzero(np.isclose(times[:, 0], t))[0]
        np.testing.assert_allclose(flats['x'][k, :, :2], states['x'][k, :, :2])
    k = np.flatnonzero(np.isclose(times[:, 0], 0.03))[0]
    np.testing.assert_allclose(flats['x'][k, :, 0], state['x'][:, 0].numpy() + 0.006)
    due = np.isclose(times[:, 0] / 0.02, np.round(times[:, 0] / 0.02), atol=1e-8)
    np.testing.assert_array_equal(controls['mpc_updated'][:, 0], due.astype(float))
    np.testing.assert_allclose(controls['cmd_acc'][..., :2], controls['mpc_acceleration'])
    saved = dict(time=times, state=states, control=controls, flat=flats,
                 exits=result[8], exit_timesteps=result[9])
    demo.save_tracking_diagnostics(saved, coord, controller, tmp_path / 'tracking.npz')
    with np.load(tmp_path / 'tracking.npz') as log:
        np.testing.assert_allclose(log['nominal_velocity_xy'][..., 0], 0.2)
        np.testing.assert_allclose(log['cmd_acceleration_xy'], controls['mpc_acceleration'])
        assert log['tracking_mode'].item() == 'mpc'
    # The same exporter works for the preexisting filter path and masks stopped samples.
    saved['state'] = {key: value.copy() for key, value in states.items()}
    saved['state']['x'][-1, 0] = np.nan
    saved['control'] = {key: value for key, value in controls.items() if not key.startswith('mpc_')}
    demo.save_tracking_diagnostics(saved, coord, object(), tmp_path / 'filter.npz')
    with np.load(tmp_path / 'filter.npz') as log:
        assert log['tracking_mode'].item() == 'velocity_filter'
        assert np.isnan(log['nominal_velocity_xy'][-1, 0]).all()
        assert 'mpc_updated' not in log


@pytest.mark.parametrize('device', DEVICES)
def test_real_multirotor_mpc_smoke(device):
    state, params, _, controller, reference = setup(device)
    vehicle = BatchedMultirotor(params, 2, state, device=state['x'].device,
                                integrator='dopri5', control_abstraction='cmd_motor_speeds')
    result = run_sim(state, vehicle, controller, reference, coordinator(device))
    assert list(result[8]) == [ExitStatus.TIMEOUT] * 2
    assert np.isfinite(result[1]['x']).all()
    assert np.isfinite(result[2]['cmd_motor_speeds']).all()
    assert controller.solve_count >= 4


def test_factory_preserves_filter_default_and_selects_mpc(demo):
    state, params, _, _, _ = setup()
    args = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_wendland_mpc.yaml'),
                            '--num-vehicles', '2'])
    control, reference = demo.build_tracking_pipeline(args.settings, params, state, torch.device('cpu'))
    assert isinstance(control, BatchedMPCTrackingControl)
    assert isinstance(reference, BatchedRampReference)
    args.settings['mpc']['enabled'] = False
    control, reference = demo.build_tracking_pipeline(args.settings, params, state, torch.device('cpu'))
    assert isinstance(control, BatchedSE3Control)
    assert isinstance(reference, BatchedVelocityReference)


@pytest.mark.parametrize('device', DEVICES)
def test_xyz_ramp_and_controller_track_z_without_altitude_pd(device):
    state, _, se3, controller, reference = setup(device, dimensions=3)
    velocity = torch.tensor([[0.2, -0.1, 0.3], [-0.1, 0.2, -0.2]],
                             device=state['x'].device, dtype=torch.float64)
    reference.set_plan(plan_id=0, time=0., positions=state['x'], velocity=velocity, idxs=[0, 1])
    flat = reference.update(0.02)
    torch.testing.assert_close(flat['x'], state['x'] + 0.02*velocity)
    expected, _ = controller.mpc.control(
        state['x'].cpu().numpy(), state['v'].cpu().numpy(), flat['x'].cpu().numpy(),
        velocity.cpu().numpy(), np.zeros((2, 3)))
    first = controller.update(0.02, state, flat)
    np.testing.assert_allclose(first['mpc_acceleration'].cpu(), expected)
    net = first['cmd_acc'].clone()
    net[:, 2] -= se3.params.g
    torch.testing.assert_close(net, first['mpc_acceleration'])
    se3.kp_pos *= 100
    se3.kd_pos *= 100
    again = controller.update(0.02, state, flat)
    torch.testing.assert_close(again['cmd_motor_speeds'], first['cmd_motor_speeds'])
    # A new plan must reanchor z too; duplicate delivery must not reanchor any axis.
    state['x'][:, 2] += 0.1
    reference.set_plan(plan_id=0, time=0., positions=state['x'], velocity=velocity, idxs=[0, 1])
    torch.testing.assert_close(reference.update(0.02)['x'], flat['x'])
    reference.set_plan(plan_id=1, time=0.02, positions=state['x'], velocity=velocity, idxs=[0, 1])
    torch.testing.assert_close(reference.update(0.02)['x'], state['x'])


def test_planar_mode_rejects_vertical_commands():
    state, _, _, controller, reference = setup()
    velocity = torch.zeros_like(state['x'])
    velocity[:, 2] = 0.1
    with pytest.raises(ValueError, match='vertical'):
        reference.set_plan(plan_id=0, time=0., positions=state['x'], velocity=velocity, idxs=[0, 1])
    plan(reference, state)
    flat = reference.update(0.)
    flat['x_dot'][:, 2] = 0.1
    with pytest.raises(ValueError, match='vertical'):
        controller.update(0., state, flat)


@pytest.mark.parametrize('device', DEVICES)
def test_real_multirotor_xyz_mpc_smoke(device, demo, tmp_path):
    x = torch.tensor([[0., 0., 0.8], [0.4, 0., 0.9], [0., 0.4, 1.], [0.1, 0.1, 1.3]],
                     device=device, dtype=torch.float64)
    device = x.device
    state = dict(x=x, v=torch.zeros_like(x), w=torch.zeros_like(x), wind=torch.zeros_like(x),
                 q=torch.tensor([[0., 0., 0., 1.]], device=device).double().repeat(4, 1),
                 rotor_speeds=torch.full((4, 4), 1788.53, device=device, dtype=torch.float64))
    params = BatchedMultirotorParams([quad_params]*4, 4, device)
    se3 = BatchedSE3Control(params, 4, device)
    controller = BatchedMPCTrackingControl(se3, 0.02, dimensions=3)
    reference = BatchedRampReference(x, dimensions=3)
    grid = Grid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9), np.linspace(-1, 3, 9))
    coord = WendlandDootCoordinator(grid=grid,
        rho_target=gmm_target(grid, [[0.3, 0.2, 1.6]], [0.3, 0.3, 0.2]),
        idxs=np.arange(4), update_period=0.04, settings=DootSettings(pd_iters=5), device=device)
    vehicle = BatchedMultirotor(params, 4, state, device=device,
                                integrator='dopri5', control_abstraction='cmd_motor_speeds')
    result = run_sim(state, vehicle, controller, reference, coord)
    assert list(result[8]) == [ExitStatus.TIMEOUT]*4
    assert np.isfinite(result[1]['x']).all()
    assert np.isfinite(result[2]['cmd_motor_speeds']).all()
    assert np.max(np.abs(result[2]['mpc_acceleration'][..., 2])) > 1e-8
    saved = dict(time=result[0], state=result[1], control=result[2], flat=result[3],
                 exits=result[8], exit_timesteps=result[9])
    demo.save_tracking_diagnostics(saved, coord, controller, tmp_path / '3d_tracking.npz')
    with np.load(tmp_path / '3d_tracking.npz') as log:
        assert log['dimensions'] == 3
        np.testing.assert_allclose(log['cmd_acceleration'], result[2]['mpc_acceleration'], atol=1e-14)
        assert np.max(np.abs(log['nominal_velocity'][..., 2])) > 1e-8


def test_3d_factory_preserves_xyz_filter_baseline(demo):
    state, params, _, _, _ = setup()
    args = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_wendland_mpc_3d.yaml'),
                            '--num-vehicles', '2'])
    control, ref = demo.build_tracking_pipeline(args.settings, params, state, state['x'].device)
    assert control.dimensions == ref.dimensions == 3
    args.settings['mpc']['enabled'] = False
    control, ref = demo.build_tracking_pipeline(args.settings, params, state, state['x'].device)
    assert isinstance(control, BatchedSE3Control)
    assert isinstance(ref, BatchedVelocityReference)
    ref.set_vel_cmd(torch.tensor([[0., 0., 0.2], [0., 0., 0.2]], dtype=torch.float64))
    ref.update(0.)
    assert torch.all(ref.update(0.01)['x_dot'][:, 2] > 0)


@pytest.fixture
def comparison_case(demo):
    import json
    comparison = importlib.import_module('compare_wendland_tracking')
    grid = Grid(*[np.linspace(-2, 2, 9)]*3)
    position = np.tile(np.array([[0., 0., 0.], [0.2, 0.1, 0.3]]), (3, 1, 1))
    metadata = json.dumps({'common': {'t_final': 0.2}})
    def run(mode):
        log = dict(dimensions=np.array(3), comparison_metadata=np.array(metadata),
                   tracking_mode=np.array(mode), position=position.copy(),
                   velocity=np.zeros_like(position), nominal_velocity=np.zeros_like(position),
                   cmd_acceleration=np.ones_like(position),
                   time=np.repeat([[0.], [0.1], [0.2]], 2, axis=1),
                   exit_timesteps=np.array([3, 3]),
                   exit_status=np.array([ExitStatus.TIMEOUT.value]*2, dtype=object))
        planner = dict(dimensions=np.array(3), grid_x=grid.x, grid_y=grid.y, grid_z=grid.z,
                       target_density=gmm_target(grid, [[0., 0., 0.]], [0.3]*3),
                       h_agent=np.array(1.), agent_indices=np.arange(2))
        return log, planner
    return comparison, run('velocity_filter'), run('mpc')


def test_comparison_includes_z_and_uses_common_population(comparison_case):
    comparison, baseline, mpc = comparison_case
    baseline[0]['velocity'][1:, :, 2] = 0.2
    mpc[0]['velocity'][1:, :, 2] = 0.1
    report = comparison.compare_runs(baseline, mpc)
    assert report['full_horizon_without_failures']
    assert report['runs']['velocity_filter']['tracking_RMS_xyz'][2] == pytest.approx(np.sqrt(0.02))
    assert report['runs']['mpc']['tracking_RMS_xyz'][2] == pytest.approx(np.sqrt(0.005))
    assert report['runs']['mpc']['requested_acceleration_effort'] == pytest.approx(1.2)
    baseline[0]['exit_timesteps'][0] = 2
    baseline[0]['exit_status'][0] = ExitStatus.COLLISION.value
    baseline[0]['position'][2, 0] = np.nan
    truncated = comparison.compare_runs(baseline, mpc)
    assert truncated['interval'] == [0., 0.1]
    assert not truncated['full_horizon_without_failures']
    assert truncated['runs']['velocity_filter']['collision_exits'] == 1
    assert truncated['runs']['mpc']['requested_acceleration_effort'] == pytest.approx(0.6)


def test_comparison_rejects_mismatched_experiments(comparison_case):
    comparison, baseline, mpc = comparison_case
    mpc[0]['comparison_metadata'] = np.array('{"common": {"t_final": 0.3}}')
    with pytest.raises(ValueError, match='settings differ'):
        comparison.compare_runs(baseline, mpc)


def test_comparison_metadata_ignores_only_tracking_selection_and_outputs(demo):
    from copy import deepcopy
    from rotorpy.world import World
    config = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_wendland_mpc_3d.yaml')]).settings
    world = World.from_file(config['common']['world_file'])
    baseline = deepcopy(config)
    baseline['mpc']['enabled'] = False
    baseline['common']['output_name'] = 'filter'
    assert demo.comparison_metadata(config, world) == demo.comparison_metadata(baseline, world)
    baseline['common']['initial']['variance_xyz'][2] *= 2
    assert demo.comparison_metadata(config, world) != demo.comparison_metadata(baseline, world)
