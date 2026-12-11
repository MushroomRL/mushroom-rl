import numpy as np
import pytest

from mushroom_rl.core import Box, Environment, EnvInfo, MultiprocessEnvironment
from mushroom_rl.core import multiprocess_environment
from mushroom_rl.environments import Gymnasium, LQR, Segway


class UnevenInfoEnv(Environment):
    def __init__(self):
        super().__init__(EnvInfo(Box(-10., 10., shape=(1,)), Box(-1., 1., shape=(1,)), gamma=.9, horizon=10))
        self._x = 0.

    def reset(self, state=None):
        self._x = float(state[0])
        info = {'x': self._x}
        if self._x != 1.:
            info['even'] = self._x
        return np.array([self._x]), info

    def step(self, action):
        info = {'v': np.array([self._x, -self._x]), 'flag': None if self._x == 0. else 1.}
        return np.array([self._x]), 0., False, info


def reset_states(env_class, seed, n_envs=3, **kwargs):
    env = MultiprocessEnvironment(env_class, n_envs=n_envs, **kwargs)
    if seed is not None:
        env.seed(seed)
    states, _ = env.reset_all(np.ones(n_envs, dtype=bool))
    env.close_all()

    return states


def assert_distinct(states):
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            assert not np.array_equal(states[i], states[j])


def test_seed():
    pytest.importorskip('gymnasium')
    first_run = reset_states(Gymnasium, 5, name='Pendulum-v1', horizon=200, gamma=.99)

    assert np.array_equal(first_run, reset_states(Gymnasium, 5, name='Pendulum-v1', horizon=200, gamma=.99))
    assert not np.array_equal(first_run, reset_states(Gymnasium, 6, name='Pendulum-v1', horizon=200, gamma=.99))
    assert not np.array_equal(reset_states(Gymnasium, None, name='Pendulum-v1', horizon=200, gamma=.99),
                              reset_states(Gymnasium, None, name='Pendulum-v1', horizon=200, gamma=.99))
    assert_distinct(first_run)


def test_seed_global_generator():
    first_run = reset_states(Segway, 5, random_start=True)

    assert np.array_equal(first_run, reset_states(Segway, 5, random_start=True))
    assert not np.array_equal(first_run, reset_states(Segway, 6, random_start=True))

    np.random.seed(3)
    assert_distinct(reset_states(Segway, None, random_start=True))


def test_reset_and_step():
    initial_states = np.array([[1., 2.], [3., 4.], [5., 6.]])
    env_mask = np.array([True, False, True])
    env = MultiprocessEnvironment(LQR, dimensions=2, n_envs=3, use_generator=True)

    states, _ = env.reset_all(np.ones(3, dtype=bool), initial_states)

    assert np.array_equal(states, initial_states)

    states, _ = env.reset_all(env_mask, initial_states[::-1])

    assert np.array_equal(states[env_mask], initial_states[::-1][env_mask])

    env.set_default_env(1)
    initial_state, _ = env.reset(np.array([1., 2.]))
    state, reward, absorbing, _ = env.step(np.array([10., 20.]))
    env.close_all()

    assert np.array_equal(initial_state, np.array([1., 2.]))
    assert np.array_equal(state, np.array([11., 22.]))
    assert reward == -371.3
    assert not absorbing


def test_construction(monkeypatch):
    monkeypatch.setattr(multiprocess_environment, 'cpu_count', lambda: 2)
    env = MultiprocessEnvironment.generate(LQR, dimensions=2)

    assert env.info.n_envs == 2
    assert env.full_name() == 'MultiprocessEnvironment.LQR'
    assert env.info.shape == (2, 2)

    env.close_all()
    env.close_all()

    env = MultiprocessEnvironment.generate(Segway, n_envs=2)

    assert env.full_name() == 'MultiprocessEnvironment.Segway'

    env.close_all()

    with pytest.raises(AssertionError):
        MultiprocessEnvironment(LQR, n_envs=1)


def test_render():
    env = MultiprocessEnvironment(Segway, n_envs=2)
    env.reset_all(np.ones(2, dtype=bool))

    frames = env.render_all(np.array([True, False]), record=True)
    frame = env.render(record=True)

    assert env.render_all(np.ones(2, dtype=bool)) is None
    assert frames.ndim == 4 and frames.shape[0] == 1 and frames.shape[-1] == 3
    assert frame.shape == frames.shape[1:]

    env.stop()
    env.close_all()


def test_stacked_info():
    env = MultiprocessEnvironment(UnevenInfoEnv, n_envs=3)

    try:
        _, info = env.reset_all(np.ones(3, dtype=bool), np.array([[0.], [1.], [2.]]))

        assert np.array_equal(info['x'], np.array([0., 1., 2.])) and '_x' not in info
        assert np.array_equal(info['even'], np.array([0., 0., 2.]))
        assert np.array_equal(info['_even'], np.array([True, False, True]))

        _, _, _, info = env.step_all(np.array([True, False, True]), np.zeros((3, 1)))

        assert np.array_equal(info['v'], np.array([[0., 0.], [0., 0.], [2., -2.]]))
        assert np.array_equal(info['_v'], np.array([True, False, True]))
        assert np.array_equal(info['flag'], np.array([0., 0., 1.]))
        assert np.array_equal(info['_flag'], np.array([False, False, True]))
    finally:
        env.close_all()
