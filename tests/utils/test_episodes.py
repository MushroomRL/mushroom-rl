import numpy as np
import pytest
import torch

from helper.arrays import assert_backend, assert_equal, make_array, to_numpy
from helper.cases import backend_devices

from mushroom_rl.core import Core, Agent
from mushroom_rl.policy import DeterministicPolicy
from mushroom_rl.approximators.parametric import LinearApproximator
from mushroom_rl.environments import Segway

from mushroom_rl.utils.episodes import batch_to_grid, grid_to_batch, split_episodes


def get_episodes(mdp, n_episodes=100, to='numpy'):
    mu = np.array([6.31154476, 3.32346271, 0.49648221])

    approximator = LinearApproximator(input_shape=mdp.info.observation_space.shape,
                                      output_shape=mdp.info.action_space.shape,
                                      weights=mu)

    policy = DeterministicPolicy(approximator)

    agent = Agent(mdp.info, policy)
    core = Core(agent, mdp)
    dataset = core.evaluate(n_episodes=n_episodes)

    return tuple(dataset.parse(to=to))


@pytest.mark.parametrize('backend, device', backend_devices('numpy', 'torch'))
def test_split(backend, device):
    torch.manual_seed(42)
    np.random.seed(42)
    arrays = get_episodes(Segway(), to=backend)
    if backend == 'torch':
        arrays = [array.to(device) for array in arrays]
    last = arrays[-1]

    last_flags, *ep_arrays = split_episodes(last, *arrays)
    flags = to_numpy(last_flags)
    valid = np.cumsum(flags, -1) - flags == 0

    expected_flags = to_numpy(last).copy()
    expected_flags[-1] = True

    assert (flags.sum(-1) == 1).all()
    assert_equal(flags[valid], expected_flags)
    for array, split in zip(arrays, ep_arrays):
        assert_backend(split, backend, device)
        assert_equal(to_numpy(split)[valid], array)
        assert not to_numpy(split)[~valid].any()

    last = make_array(backend, [False, False, True, False, False], device)
    reward = make_array(backend, [1., 2., 3., 4., 5.], device)

    last_flags, reward_ep = split_episodes(last, reward)

    assert_equal(last_flags, [[False, False, True], [False, True, False]], backend, device)
    assert_equal(reward_ep, [[1., 2., 3.], [4., 5., 0.]], backend, device)

    last = make_array(backend, [False, False, False], device)
    last_flags, reward_ep = split_episodes(last, reward[:3])

    assert_equal(last_flags, [False, False, True], backend, device)
    assert_equal(reward_ep, [1., 2., 3.], backend, device)


@pytest.mark.parametrize('backend, device', backend_devices('numpy', 'torch'))
def test_batch_to_grid(backend, device):
    mask = make_array(backend, [[False, True, True], [True, True, True], [True, True, False]], device)
    reward = make_array(backend, [1., 2., 3., 4., 5., 6., 7.], device)
    last = make_array(backend, [False, False, False, True, True, True, True], device)

    reward_grid, last_grid = batch_to_grid(mask, reward, last)

    assert_equal(reward_grid, [[0., 1., 2.], [3., 4., 5.], [6., 7., 0.]], backend, device)
    assert_equal(last_grid, [[False, False, False], [False, True, True], [True, True, False]], backend, device)
    assert_equal(grid_to_batch(mask, 7, reward_grid), reward, backend, device)
    reward_batch, last_batch = grid_to_batch(mask, 7, reward_grid, last_grid)
    assert_equal(reward_batch, reward, backend, device)
    assert_equal(last_batch, last, backend, device)

    reward_flat, last_flat = batch_to_grid(None, reward, last)
    assert reward_flat is reward and last_flat is last
    assert grid_to_batch(None, 7, reward) is reward
    reward_flat, last_flat = grid_to_batch(None, 7, reward, last)
    assert reward_flat is reward and last_flat is last
