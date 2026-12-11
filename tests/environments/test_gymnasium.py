import numpy as np
import pytest

from helper.envs import discrete_action, rollout

gym = pytest.importorskip('gymnasium')

from mushroom_rl.environments.gymnasium_env import Gymnasium  # noqa: E402


def test_gymnasium():
    np.random.seed(1)
    env = Gymnasium('Acrobot-v1', 1000, .99)
    env.seed(1)
    ns = rollout(env, discrete_action)

    assert np.allclose(ns, np.load('tests/environments/data/test_gymnasium.npy'))


def test_reset_state():
    env = Gymnasium('MountainCar-v0', 1000, .99)
    env.seed(1)
    initial_state = np.array([-.75, -.02])
    state, _ = env.reset(initial_state)
    assert np.array_equal(state, initial_state)
    assert not np.shares_memory(state, initial_state)
    for i in range(5):
        ns, r, ab, _ = env.step(np.array([2]))
    ns_test = np.array([-0.8097278, -0.0063345535])

    assert np.allclose(ns, ns_test)
    assert r == -1.
    assert not ab
    assert np.array_equal(initial_state, np.array([-.75, -.02]))

    env = Gymnasium('CartPole-v1', 1000, .99)
    env.seed(1)
    initial_state = np.array([.1, 0., .1, 0.])
    state, _ = env.reset(initial_state)
    assert np.array_equal(state, initial_state)
    for i in range(5):
        ns, r, ab, _ = env.step(np.array([1]))
    ns_test = np.load('tests/environments/data/test_reset_state_cart_pole.npy')

    assert np.allclose(ns, ns_test)
    assert r == 1.
    assert not ab

    for name in ['Pendulum-v1', 'FrozenLake-v1']:
        env = Gymnasium(name, 100, .99)
        state, _ = env.reset()
        with pytest.raises(NotImplementedError):
            env.reset(state)


def test_render():
    env = Gymnasium('Pendulum-v1', 200, .99, headless=True)
    for _ in range(2):
        env.seed(1)
        env.reset()
        frames = []
        for i in range(3):
            env.step(np.array([.5]))
            frames.append(env.render(record=True))
            assert np.array_equal(frames[-1], env.env.render())
            assert env.render(record=False) is None
        env.stop()

        assert all(frame.shape == (500, 500, 3) and frame.dtype == np.uint8 for frame in frames)
        assert not np.array_equal(frames[0], frames[1])
        assert not np.array_equal(frames[1], frames[2])


def test_construction():
    env = Gymnasium('CartPole-v1', 100, .99, wrappers=[(gym.wrappers.TimeAwareObservation, dict())])

    assert env.info.observation_space.shape == (5,)
    assert env.full_name() == 'Gymnasium.CartPole-v1'
    assert Gymnasium('CartPole-v1', None, .99).info.horizon == 500

    with pytest.raises(RuntimeError):
        Gymnasium('Blackjack-v1', None, .99)
    with pytest.raises(ValueError):
        Gymnasium('Blackjack-v1', 10, .99)


def test_info():
    env = Gymnasium('CartPole-v1', 100, .99, wrappers=[(gym.wrappers.RecordEpisodeStatistics, dict())])
    env.seed(0)
    _, info = env.reset()
    n_steps, absorbing = 0, False
    while not absorbing:
        _, _, absorbing, info = env.step(np.array([0]))
        n_steps += 1

    assert set(info) == {'episode_r', 'episode_l', 'episode_t'}
    assert info['episode_l'] == n_steps and info['episode_r'] == n_steps
