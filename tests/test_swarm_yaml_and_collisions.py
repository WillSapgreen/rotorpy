"""Configuration precedence and optional drone-contact regression checks."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rotorpy.simulate import ExitStatus, safety_exit_batch, simulate_batch

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module('basic_usage_swarm')


def test_legacy_yaml_preserves_cli_defaults(demo):
    plain = demo.parse_args([])
    configured = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_swarm.yaml')])
    assert configured.settings == plain.settings


def test_explicit_cli_overrides_yaml(demo):
    args = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage_swarm.yaml'),
                            '--num-vehicles', '30', '--num-samples', '10', '--use-cbf',
                            '--check-drone-collisions', '--drone-collision-radius', '0.12'])
    assert args.settings['common']['num_vehicles'] == 30
    assert args.settings['common']['num_samples'] == 10
    assert args.settings['common']['check_drone_collisions'] is True
    assert args.settings['common']['drone_collision_radius'] == 0.12
    assert args.settings['cbf']['enabled'] is True


def test_cli_can_disable_yaml_flags(demo, tmp_path):
    config = tmp_path / 'run.yaml'
    config.write_text('common:\n  check_drone_collisions: true\ncbf:\n  enabled: true\n')
    args = demo.parse_args(['--config', str(config), '--no-check-drone-collisions', '--no-use-cbf'])
    assert args.settings['common']['check_drone_collisions'] is False
    assert args.settings['cbf']['enabled'] is False


def test_single_config_and_dispatch(demo, monkeypatch):
    args = demo.parse_args(['--config', str(EXAMPLES / 'configs/basic_usage.yaml')])
    c = args.settings['common']
    assert c['mode'] == 'single' and c['num_vehicles'] == 1
    assert c['wind']['kind'] == 'sinusoid' and c['estimator'] == 'wind_ukf'
    assert c['trajectory']['radius'] == [3, 3, 0]
    assert c['trajectory']['frequency'] == [0.15, 0.15, 0]
    assert c['controller']['kp_att'] == 310
    assert c['imu']['sampling_rate'] == 100
    assert not args.settings['doot']['enabled']
    sentinel = object()
    monkeypatch.setattr(demo, 'run_single', lambda args: sentinel)
    assert demo.run_world(args) is sentinel


def test_paths_resolve_against_yaml(demo, tmp_path, monkeypatch):
    config = tmp_path / 'run.yaml'
    (tmp_path / 'world.json').write_text('{}')
    config.write_text('common:\n  world_file: world.json\n  output_folder: output\n')
    monkeypatch.chdir(EXAMPLES)
    args = demo.parse_args(['--config', str(config)])
    assert args.settings['common']['world_file'] == str(tmp_path / 'world.json')
    assert args.settings['common']['output_folder'] == str(tmp_path / 'output')


@pytest.mark.parametrize('content', [
    'common:\n  num_vehicels: 30\n',
    'doot:\n  algorithm: unknown_planner\n',
    'mpc:\n  enabled: true\n',  # Legacy DOOT does not supply scheduled ramp plans.
    'mpc:\n  enabled: \"true\"\n',
    'mpc:\n  Nh: 0\n',
    'common:\n  mode: single\n  num_vehicles: 2\n',
    'common:\n  check_drone_collisions: "false"\n',
])
def test_invalid_configuration_rejected(demo, tmp_path, content):
    config = tmp_path / 'invalid.yaml'
    config.write_text(content)
    with pytest.raises(SystemExit):
        demo.parse_args(['--config', str(config)])


def states(points, device='cpu'):
    x = torch.tensor(points, dtype=torch.float64, device=device)
    q = torch.zeros((x.shape[0], 4), dtype=x.dtype, device=x.device)
    q[:, 3] = 1.0  # Identity attitude in RotorPy's xyzw convention.
    return {'x': x, 'v': torch.zeros_like(x), 'q': q, 'w': torch.zeros_like(x),
            'wind': torch.zeros_like(x)}


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_contacts_and_self_exclusion(enabled, device):
    state = states([[0, 0, 0], [0.5, 0, 0], [4, 0, 0]], device)
    _, contacts = safety_exit_batch(None, 0.25, state, {}, {}, check_collisions=False,
                                   check_drone_collisions=enabled)
    assert contacts.tolist() == ([True, True, False] if enabled else [False]*3)
    # One drone must never collide with itself.
    _, contacts = safety_exit_batch(None, 0.25, states([[0, 0, 0]], device), {}, {},
                                   check_collisions=False, check_drone_collisions=True)
    assert contacts.tolist() == [False]


def test_collision_radius_and_coincident_positions():
    state = states([[0, 0, 0], [0, 0, 0], [0.3, 0, 0]])
    _, contacts = safety_exit_batch(None, 0.25, state, {}, {}, check_collisions=False,
                                   check_drone_collisions=True, drone_collision_radius=0.1)
    assert contacts.tolist() == [True, True, False]


@pytest.mark.parametrize('enabled', [False, True])
def test_simulator_stops_both_drones_only_when_enabled(enabled):
    state = states([[0, 0, 0], [0.1, 0, 0]])
    vehicles = SimpleNamespace(num_drones=2, statedot=lambda *args: {})
    controller = SimpleNamespace(update=lambda *args, **kwargs: {'cmd_motor_speeds': torch.zeros(2, 4)})
    trajectory = SimpleNamespace(update=lambda t: {'x': state['x'].clone()})
    imu = SimpleNamespace(measurement=lambda *args, **kwargs: {'accel': torch.zeros(2, 3)})
    wind = SimpleNamespace(update=lambda *args: torch.zeros(2, 3))
    result = simulate_batch(None, state, vehicles, controller, trajectory, wind, imu,
                            t_final=0.0, t_step=0.01, safety_margin=0.25,
                            terminate=False, check_collisions=False,
                            check_drone_collisions=enabled)
    expected = ExitStatus.COLLISION if enabled else ExitStatus.TIMEOUT
    assert list(result[8]) == [expected, expected]
    np.testing.assert_array_equal(result[9], [1, 1])


def test_independent_worlds_are_not_a_shared_swarm():
    with pytest.raises(ValueError, match='shared world'):
        safety_exit_batch([None, None], 0.25, states([[0, 0, 0], [0, 0, 0]]), {}, {},
                          check_collisions=False, check_drone_collisions=True)


def test_mpc_yaml_and_explicit_disable(demo):
    config = str(EXAMPLES / 'configs/basic_usage_wendland_mpc.yaml')
    args = demo.parse_args(['--config', config])
    assert args.settings['mpc']['enabled']
    assert args.settings['mpc']['update_period'] == 0.05
    assert args.settings['doot']['update_period'] == 0.85
    assert args.settings['common']['wind']['kind'] == 'none'
    assert not args.settings['cbf']['enabled']
    disabled = demo.parse_args(['--config', config, '--no-use-mpc'])
    assert not disabled.settings['mpc']['enabled']
    assert disabled.settings['common'] == args.settings['common']
    assert disabled.settings['doot'] == args.settings['doot']


@pytest.mark.parametrize('period', [0.085, 0.1, 1.0])
def test_mpc_period_must_align_with_physics_and_planning(demo, tmp_path, period):
    config = tmp_path / 'bad.yaml'
    config.write_text(f'doot:\n  algorithm: wendland\nmpc:\n  enabled: true\n  update_period: {period}\n')
    with pytest.raises(SystemExit):
        demo.parse_args(['--config', str(config)])
