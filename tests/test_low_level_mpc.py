"""MPC invariants and parity-tool failure checks; not MATLAB equivalence tests."""
import importlib
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from rotorpy.controllers.low_level_mpc import LowLevelMPC, MPCSettings


@pytest.mark.parametrize('nh', [1, 3, 10])
def test_exact_terminal_cost_preserves_infinite_horizon_gain(nh):
    mpc = LowLevelMPC(0.085, MPCSettings(Nh=nh))
    np.testing.assert_allclose(mpc.K, mpc.K_inf, rtol=1e-10, atol=1e-12)
    for p in mpc.P_seq:
        np.testing.assert_allclose(p, mpc.P_inf, rtol=1e-10, atol=1e-12)
    assert mpc.rho_cl < 1


def test_drift_compensated_equilibrium_and_translation_invariance():
    mpc = LowLevelMPC(0.085)
    p = np.array([[1., -2.], [0.5, 3.]])
    vt = np.array([[0.2, -0.1], [0.4, 0.3]])
    d = np.array([[0.05, 0.1], [-0.1, 0.02]])
    u, count = mpc.control(p, vt - d, p, vt, d)
    np.testing.assert_allclose(u, 0, atol=1e-14)
    assert count == 0
    ref = p + np.array([[0.5, -0.2], [1., 2.]])
    original, _ = mpc.control(p, vt - d, ref, vt, d)
    shifted, _ = mpc.control(p + 100, vt - d, ref + 100, vt, d)
    np.testing.assert_allclose(shifted, original, atol=1e-13)


def test_inactive_box_matches_riccati_feedback():
    settings = dict(Nh=3, gamma=1.5)
    free = LowLevelMPC(0.085, MPCSettings(**settings))
    box = LowLevelMPC(0.085, MPCSettings(**settings, u_max=100))
    p = np.array([[0.2, -0.3, 0.1], [0.5, 0.6, -0.1]])
    v = p / 3
    zero = np.zeros_like(p)
    expected, _ = free.control(p, v, zero, zero, zero)
    actual, n_active = box.control(p, v, zero, zero, zero)
    assert n_active == 0
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    # The optimized horizon satisfies the independent condensed stationarity condition.
    np.testing.assert_allclose(box.H @ box.last_sequence + box.last['f'], 0, atol=1e-11)


def test_one_step_box_has_closed_form_solution():
    mpc = LowLevelMPC(0.1, MPCSettings(Nh=1, gamma=2, u_max=0.3))
    p = np.array([[100., 0.], [-100., 0.1]])
    zero = np.zeros_like(p)
    actual, n_active = mpc.control(p, zero, zero, zero, zero)
    expected = np.clip(-mpc.K[0, 0] * p, -0.3, 0.3)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert n_active == 2
    np.testing.assert_array_equal(mpc.last['active_mask'], [True, True, False, False])


def test_active_horizon_satisfies_box_and_optimality():
    mpc = LowLevelMPC(0.085, MPCSettings(gamma=2, u_max=0.3))
    p = np.array([[10., -7.], [-12., 0.1]])
    v = np.array([[2., 1.], [0., -0.3]])
    zero = np.zeros_like(p)
    u, n_active = mpc.control(p, v, zero, zero, zero)
    sequence = mpc.last_sequence
    assert n_active > 0
    assert np.max(np.abs(sequence)) <= 0.3 + 1e-12
    gradient = mpc.H @ sequence + mpc.last['f']
    residual = sequence - np.clip(sequence - gradient, -0.3, 0.3)
    np.testing.assert_allclose(residual, 0, atol=1e-9)
    np.testing.assert_array_equal(u, sequence[0].reshape(p.shape, order='F'))
    assert not np.array_equal(p, u)  # The controller returns acceleration without mutating position.
    np.testing.assert_array_equal(p, [[10., -7.], [-12., 0.1]])


@pytest.mark.parametrize('kwargs', [{'Nh': True}, {'Nh': 0}, {'Nh': 2.5},
                                    {'Q_u': 0}, {'gamma': np.nan}, {'u_max': -1}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        MPCSettings(**kwargs)


def test_rejects_invalid_state_shapes():
    mpc = LowLevelMPC(0.1)
    with pytest.raises(ValueError):
        mpc.control(*([np.zeros(2)] * 5))
    with pytest.raises(ValueError):
        mpc.control(np.zeros((2, 2)), *([np.zeros((1, 2))] * 4))


@pytest.fixture
def parity_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'matlab_parity'))
    return (importlib.import_module('parity_mpc_python'),
            importlib.import_module('parity_compare'))


def test_runner_exports_production_horizon(parity_tools):
    runner, _ = parity_tools
    raw = dict(name='box', Nh=3, has_u_max=1, u_max_value=0.3,
               dt=0.085, Q_x=1., Q_u=3.5, gamma=2.,
               pos=np.array([[10., -10.], [1., 2.]]))
    for key in ('vel', 'p_ref', 'v_tgt', 'd'):
        raw[key] = np.zeros((2, 2))
    out = runner.run(raw)
    assert out['P_seq'].shape == (4, 2, 2)
    assert out['K_seq'].shape == (3, 2)
    assert out['active_mask'].shape == (1, 4)
    assert out['U_full'].shape == (3, 4)
    np.testing.assert_array_equal(out['u'], out['U_full'][0].reshape(2, 2, order='F'))
    assert out['first_move_matches'] == 1


@pytest.fixture
def comparison_files(tmp_path, parity_tools):
    _, compare = parity_tools
    py_dir, ml_dir = tmp_path / 'python', tmp_path / 'matlab'
    py_dir.mkdir()
    ml_dir.mkdir()
    # Synthetic outputs test comparator behavior only, not control mathematics.
    values = {key: np.zeros((1, 1)) for key in compare.MPC_ORDER if key not in compare.MPC_BOX}
    savemat(py_dir / 'python_paper.mat', values)
    savemat(ml_dir / 'matlab_paper.mat', values)
    return py_dir, ml_dir, values


def test_comparison_requires_every_reference_fixture(parity_tools, comparison_files):
    _, compare = parity_tools
    py, ml, values = comparison_files
    assert not compare.compare_directories(py, ml, group='mpc')
    savemat(ml / 'matlab_gamma2.mat', values)
    assert compare.compare_directories(py, ml, group='mpc')


@pytest.mark.parametrize('problem', ['missing_field', 'nan', 'count', 'unknown_field'])
def test_comparison_rejects_incomplete_or_invalid_outputs(parity_tools, comparison_files, problem):
    _, compare = parity_tools
    py, ml, values = comparison_files
    if problem == 'missing_field':
        del values['K']
    elif problem == 'nan':
        values['u'] = np.array([[np.nan]])
    elif problem == 'count':
        values['n_active'] = np.array([[1e-10]])  # Discrete counts must match exactly.
    else:
        values['misspelled_field'] = 1.
    savemat(py / 'python_paper.mat', values)
    assert compare.compare_directories(py, ml, group='mpc')


@pytest.mark.parametrize('limit', [None, 0.15])
def test_xyz_mpc_axis_permutation_and_vertical_tracking(limit):
    mpc = LowLevelMPC(0.05, MPCSettings(Nh=4, gamma=1.5, u_max=limit))
    p = np.array([[0.3, -0.2, 0.7], [-0.1, 0.5, -0.6]])
    v = np.array([[0.1, 0., -0.2], [0.2, -0.1, 0.3]])
    target_v = np.array([[0., 0., 0.8], [0., 0., -0.9]])
    zero = np.zeros_like(p)
    u, count = mpc.control(p, v, zero, target_v, zero)
    permutation = [2, 0, 1]
    shuffled, shuffled_count = mpc.control(p[:, permutation], v[:, permutation], zero,
                                          target_v[:, permutation], zero)
    np.testing.assert_allclose(shuffled, u[:, permutation], atol=1e-11)
    assert count == shuffled_count
    assert np.max(np.abs(u[:, 2])) > 0
    if limit is not None:
        assert np.max(np.abs(u)) <= limit + 1e-12
        assert count > 0
    # An exact moving XYZ reference remains a zero-acceleration equilibrium.
    equilibrium, _ = mpc.control(p, target_v, p, target_v, zero)
    np.testing.assert_allclose(equilibrium, 0., atol=1e-12)
