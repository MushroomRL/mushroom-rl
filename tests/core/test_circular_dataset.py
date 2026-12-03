import numpy as np
import pytest
import torch

from mushroom_rl.core import MDPInfo, AgentInfo, Dataset
from mushroom_rl.core.circular_dataset import CircularDataset, SequentialCircularDataset, VectorizedCircularDataset
from mushroom_rl.core.dataset_info import DatasetInfo
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.core.spaces import Box


def make_block(states, lasts, rewards=None, continuing=False):
    n = len(states)
    states = np.array(states, dtype=float)[:, None]
    rewards = np.zeros(n) if rewards is None else np.array(rewards, dtype=float)
    return Dataset.from_array(states, np.zeros((n, 1)), rewards, states + 0.5, np.zeros(n, dtype=bool),
                              np.array(lasts, dtype=bool), continuing=continuing)


def make_wrapped_buffer():
    # episode A = 10, 11, 12 (reward 1 each), then episode B = 20, 21, 22, 23 (reward 2 each): the buffer holds
    # [22, 23, 12, 20, 21], A's first two steps overwritten
    first = make_block([10, 11, 12], [False, False, True], rewards=[1, 1, 1])
    second = make_block([20, 21, 22, 23], [False, False, False, True], rewards=[2, 2, 2, 2])
    buffer = CircularDataset(first._dataset_info, 5)
    buffer.append_replay_batch(first)
    buffer.append_replay_batch(second)
    return buffer


def make_step(value, last):
    return np.array([float(value)]), np.zeros(1), float(value), np.array([value + 0.5]), False, last


def make_open_buffer():
    buffer = make_wrapped_buffer()
    buffer.append_replay_batch(make_block([30], [False]))
    return buffer


def make_flattened_block():
    info = DatasetInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                       horizon=100, gamma=0.5, state_shape=(1,), state_dtype=np.float64,
                       action_shape=(1,), action_dtype=np.float64, policy_state_shape=None, n_envs=2)
    grid = VectorizedDataset(info, n_steps=2)
    for t in range(2):
        values = 10. * np.arange(2) + t
        step = (values[:, None], np.zeros((2, 1)), np.zeros(2), values[:, None] + 0.5, np.zeros(2, dtype=bool),
                np.zeros(2, dtype=bool))
        grid.append_vectorized(step, [{}] * 2, np.ones(2, dtype=bool))
    return grid.flatten()


def test_append_batch():
    first = make_block([10, 11, 12], [False, False, True])
    second = make_block([20, 21, 22, 23], [False, False, False, True])
    buffer = CircularDataset(first._dataset_info, 5)

    buffer.append_batch(first)
    buffer.append_batch(second)

    assert np.array_equal(buffer.state[:, 0], np.array([22., 23., 12., 20., 21.]))
    assert np.array_equal(buffer.last, np.array([False, True, True, False, False]))
    assert buffer.write_head == 2 and buffer.full and len(buffer) == 5


def test_append_empty():
    buffer = CircularDataset(make_block([0], [False])._dataset_info, 4)
    buffer.append_batch(make_block([0, 1], [False, False]))

    buffer.append_batch(make_block([], []))
    buffer.append_batch(make_block([2], [True], continuing=True))

    assert np.array_equal(buffer.state[:, 0], np.array([0., 1., 2.]))
    assert np.array_equal(buffer.last, np.array([False, False, True]))

    buffer = CircularDataset(make_block([0], [False])._dataset_info, 4)
    buffer.append_replay_batch(make_block([0, 1], [False, False]))

    positions, written, start = buffer.append_replay_batch(make_block([], []))

    assert len(positions) == 0 and written is None and start == 2
    assert buffer.write_head == 2 and np.array_equal(buffer.last, np.array([False, False]))

    buffer.append_replay_batch(make_block([2], [True], continuing=True))

    assert np.array_equal(buffer.last, np.array([False, False, True]))


def test_unsupported():
    source = make_wrapped_buffer()
    buffer = CircularDataset(source._dataset_info, 8)

    with pytest.raises(AssertionError):
        make_block([0, 1], [False, True]).append_batch(source)
    with pytest.raises(AssertionError):
        buffer.append_batch(source)
    with pytest.raises(AssertionError):
        buffer.append_replay_batch(source)

    buffer = CircularDataset(make_block([0], [False])._dataset_info, 3)

    buffer.append(make_step(1, False), {'value': 1.})

    assert buffer.info == {}
    assert buffer.episode_info == {}
    assert buffer.theta is None

    buffer = CircularDataset(make_block([0], [False])._dataset_info, 3)

    with pytest.raises(TypeError):
        buffer.append_episode_info({'seed': 1})
    with pytest.raises(TypeError):
        buffer.append_theta(np.ones(2))

    buffer = make_wrapped_buffer()

    with pytest.raises(NotImplementedError):
        buffer.reserve(10)

    calls = [
        lambda: CircularDataset.append_replay_batch(None, None),
        lambda: CircularDataset.sample(None, 1),
        lambda: CircularDataset.stored(None, None),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            call()

    buffer = make_wrapped_buffer()
    block = make_block([30, 31], [False, True])
    readers = [
        lambda: buffer + block, lambda: buffer.__iadd__(block), lambda: buffer + buffer, lambda: buffer[0:3],
        lambda: buffer[np.array([0, 3])], lambda: buffer.get_view(slice(0, 2)), lambda: buffer.flatten(),
        lambda: buffer.parse(), lambda: buffer.parse_policy_state(), lambda: buffer.select_first_episodes(1),
        lambda: buffer.select_random_samples(2), lambda: buffer.get_init_states(), lambda: buffer.compute_J(),
        lambda: buffer.undiscounted_return, lambda: buffer.compute_metrics(), lambda: buffer.episodes_length,
        lambda: buffer.last_or_boundary, lambda: buffer.n_episodes, lambda: buffer.n_absorbing_episodes,
    ]

    for call in readers:
        with pytest.raises(NotImplementedError):
            call()
    with pytest.raises(AssertionError):
        block + buffer
    with pytest.raises(AssertionError):
        block += buffer


def test_append():
    buffer = CircularDataset(make_block([0], [False])._dataset_info, 3)

    for value, last in [(1, False), (2, False), (3, True), (4, False), (5, False)]:
        buffer.append(make_step(value, last), {})

    assert np.array_equal(buffer.state[:, 0], np.array([4., 5., 3.]))
    assert np.array_equal(buffer.last, np.array([False, False, True]))
    assert buffer.write_head == 2 and buffer.full
    assert np.array_equal(buffer.reward, np.array([4., 5., 3.]))
    assert np.array_equal(buffer._layout.ring_tails, np.array([1]))

    buffer.append_batch(make_block([6], [True], rewards=[6], continuing=True))

    assert np.array_equal(buffer.state[:, 0], np.array([4., 5., 6.]))
    assert np.array_equal(buffer.reward, np.array([4., 5., 6.]))
    assert np.array_equal(buffer.last, np.array([False, False, True]))


def test_append_policy_state():
    states = np.array([[1.], [2.]])
    buffer = CircularDataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                        np.array([False, False]), policy_state=np.array([[10.], [20.]]),
                                        policy_next_state=np.array([[20.], [30.]]))

    buffer.append(make_step(3, True) + (np.array([30.]), np.array([40.])), {})

    assert np.array_equal(buffer.state[:, 0], np.array([3., 2.]))
    assert np.array_equal(buffer.policy_state[:, 0], np.array([30., 20.]))
    assert np.array_equal(buffer.policy_next_state[:, 0], np.array([40., 30.]))


def test_append_replay_batch_policy_state():
    states = np.array([[1.], [2.]])
    buffer = CircularDataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                        np.array([False, True]), policy_state=np.array([[10.], [20.]]),
                                        policy_next_state=np.array([[11.], [21.]]), max_size=3)
    states = np.array([[3.], [4.]])
    block = Dataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                               np.array([False, True]), policy_state=np.array([[30.], [40.]]),
                               policy_next_state=np.array([[31.], [41.]]))

    buffer.append_replay_batch(block)

    assert np.array_equal(buffer.state[:, 0], np.array([4., 2., 3.]))
    assert np.array_equal(buffer.policy_state[:, 0], np.array([40., 20., 30.]))
    assert np.array_equal(buffer.policy_next_state[:, 0], np.array([41., 21., 31.]))


def test_append_open_episodes():
    buffer = make_open_buffer()
    state, last = buffer.state.copy(), buffer.last.copy()

    assert np.array_equal(buffer.last, np.array([False, True, False, False, False]))
    assert np.array_equal(buffer._layout.ring_tails, np.array([2])) and buffer.write_head == 3
    with pytest.raises(AssertionError):
        buffer.append_replay_batch(make_flattened_block())
    assert np.array_equal(buffer.state, state) and np.array_equal(buffer.last, last) and buffer.write_head == 3

    buffer = make_wrapped_buffer()

    with pytest.raises(ValueError):
        buffer.append_replay_batch(make_block([30], [True], continuing=True))
    assert buffer.write_head == 2


def test_clear():
    buffer = make_wrapped_buffer()

    buffer.clear()

    assert len(buffer) == 0 and buffer.write_head == 0 and not buffer.full

    buffer.append_replay_batch(make_block([10, 11, 12], [False, False, True]))

    assert np.array_equal(buffer.state[:, 0], np.array([10., 11., 12.]))
    assert buffer.write_head == 3
    assert np.array_equal(buffer.last, np.array([False, False, True]))
    assert len(buffer._layout.ring_tails) == 0

    buffer = make_open_buffer()

    buffer.clear()

    assert len(buffer) == 0 and buffer.write_head == 0 and not buffer.full
    assert len(buffer._layout.ring_tails) == 0


def test_policy_state_conversion():
    states = np.array([[1.], [2.]])
    buffer = CircularDataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                        np.array([False, True]), policy_state=np.array([[10.], [20.]]),
                                        policy_next_state=np.array([[11.], [21.]]), max_size=3)
    states = np.array([[3.], [4.]])
    buffer.append_replay_batch(Dataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states,
                                                  np.zeros(2, dtype=bool), np.array([False, True]),
                                                  policy_state=np.array([[30.], [40.]]),
                                                  policy_next_state=np.array([[31.], [41.]])))

    converted = buffer.to_backend('torch')

    assert np.array_equal(buffer.state[:, 0], np.array([4., 2., 3.]))
    assert np.array_equal(buffer.policy_state[:, 0], np.array([40., 20., 30.]))
    assert torch.equal(converted.state[:, 0], torch.tensor([4., 2., 3.], dtype=converted.state.dtype))
    assert torch.equal(converted.policy_state[:, 0], torch.tensor([40., 20., 30.], dtype=converted.policy_state.dtype))
    assert torch.equal(converted.policy_next_state[:, 0],
                       torch.tensor([41., 21., 31.], dtype=converted.policy_next_state.dtype))


def test_to_backend():
    buffer = make_wrapped_buffer()

    converted = buffer.to_backend('torch')

    assert buffer.to_backend('numpy') is buffer
    assert isinstance(converted, SequentialCircularDataset) and converted.max_size == 5
    assert converted.write_head == 2 and converted.full
    assert torch.equal(converted.state[:, 0], torch.tensor([22., 23., 12., 20., 21.], dtype=converted.state.dtype))
    assert torch.equal(converted.last, torch.tensor([False, True, True, False, False]))

    converted.append_replay_batch(make_block([30, 31], [False, True]))

    assert torch.equal(converted.state[:, 0], torch.tensor([22., 23., 30., 31., 21.], dtype=converted.state.dtype))

    buffer = make_open_buffer()
    buffer._dataset_info.agent_backend_name = 'torch'
    state, last = buffer.state.copy(), buffer.last.copy()

    converted = buffer.to_backend('numpy')
    converted.append_replay_batch(make_block([30, 31], [False, True]))

    assert converted is not buffer
    assert np.array_equal(buffer.state, state) and np.array_equal(buffer.last, last)

    buffer = make_open_buffer()
    converted = buffer.to_backend('torch')

    assert np.array_equal(converted.state.numpy(), buffer.state) and np.array_equal(converted.last.numpy(), buffer.last)
    assert np.array_equal(converted._layout.ring_tails.numpy(), buffer._layout.ring_tails)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_save_load(tmpdir, backend):
    buffer = make_open_buffer().to_backend(backend)
    path = tmpdir / 'open_ring.msh'

    buffer.save(path)
    loaded = CircularDataset.load(path)

    assert loaded.write_head == buffer.write_head and loaded.full == buffer.full
    assert bool((loaded._layout.ring_tails == buffer._layout.ring_tails).all())
    assert bool((loaded.state == buffer.state).all()) and bool((loaded.last == buffer.last).all())

    for dataset in (buffer, loaded):
        dataset.append_replay_batch(make_block([30, 31], [False, True]))

    assert bool((loaded.state == buffer.state).all()) and bool((loaded.last == buffer.last).all())


def test_from_array():
    states = np.arange(3.)[:, None]
    buffer = CircularDataset.from_array(states, np.zeros((3, 1)), np.ones(3), states, np.zeros(3, dtype=bool),
                                        np.array([False, True, False]), max_size=5)
    continuing = CircularDataset.from_array(states[:2], np.zeros((2, 1)), np.ones(2), states[:2],
                                            np.zeros(2, dtype=bool), np.array([False, True]), continuing=True,
                                            max_size=3)

    assert isinstance(buffer, SequentialCircularDataset) and buffer.max_size == 5 and buffer.write_head == 3
    assert np.array_equal(buffer.last, np.array([False, True, False]))
    assert np.array_equal(buffer._layout.ring_tails, np.array([2]))
    assert continuing.max_size == 3 and not continuing.full
    assert np.array_equal(continuing.last, np.array([False, True]))
    assert len(continuing._layout.ring_tails) == 0
    with pytest.raises(ValueError):
        CircularDataset.from_array(states, np.zeros((3, 1)), np.ones(3), states, np.zeros(3, dtype=bool),
                                   np.array([False, True, False]), max_size=2)


def test_generate():
    mdp_info = MDPInfo(Box(-np.ones(1), np.ones(1), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.9, 10)
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='numpy')

    buffer = CircularDataset.generate(mdp_info, agent_info, 4)
    buffer.append(make_step(1, True), {})

    assert isinstance(buffer, SequentialCircularDataset) and buffer.max_size == 4
    assert len(buffer) == 1 and buffer.write_head == 1 and not buffer.full
    assert np.array_equal(buffer.state[:, 0], np.array([1.]))

    vectorized_info = MDPInfo(Box(-np.ones(1), np.ones(1), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.9, 10,
                              n_envs=2)
    ring = CircularDataset.generate(vectorized_info, agent_info, 8)
    ring.append_replay_batch(make_grid(3))

    assert isinstance(ring, VectorizedCircularDataset) and ring.max_size == 8 and len(ring) == 3


def make_grid_info(n_envs=2):
    return DatasetInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                       horizon=100, gamma=0.5, state_shape=(1,), state_dtype=np.float64,
                       action_shape=(1,), action_dtype=np.float64, policy_state_shape=None, n_envs=n_envs)


def make_grid(n_steps, n_envs=2):
    grid = VectorizedDataset(make_grid_info(n_envs), n_steps=40)
    append_grid_steps(grid, range(n_steps))
    return grid.consume()


def append_grid_steps(grid, steps):
    n_envs = grid._data.n_envs
    for t in steps:
        values = 10. * np.arange(n_envs) + t
        step = (values[:, None], np.zeros((n_envs, 1)), np.zeros(n_envs), values[:, None] + .5,
                np.zeros(n_envs, dtype=bool), np.zeros(n_envs, dtype=bool))
        grid.append_vectorized(step, [{}] * n_envs, np.ones(n_envs, dtype=bool))


def test_vectorized():
    buffer = CircularDataset(make_grid_info(), 6)
    cells, written, start = buffer.append_replay_batch(make_grid(0))

    assert isinstance(buffer, VectorizedCircularDataset)
    assert len(cells) == len(written) == 0 and start == 0 and len(buffer) == 0 and buffer.stride == 2

    grid = VectorizedDataset(make_grid_info(), n_steps=40)
    for steps in ([0, 1], [2, 3]):
        append_grid_steps(grid, steps)
        cells, written, start = buffer.append_replay_batch(grid.consume())
        grid.clear(keep_leftovers=True)
    positions, valid = buffer.walk_forward(np.array([2]), 3)

    assert np.array_equal(cells, [4, 5, 0, 1]) and written.all() and start == 4
    assert buffer.full and buffer.write_head == 2 and len(buffer) == 3 and buffer.n_steps == buffer.size == 6
    assert np.array_equal(buffer.state[:, 0], [3., 13., 1., 11., 2., 12.])
    assert np.array_equal(positions, [[2, 4, 0, 0]]) and np.array_equal(valid, [[True, True, True, False]])
    assert buffer.to_backend('numpy') is buffer

    with pytest.raises(ValueError, match='rows'):
        buffer.append_replay_batch(make_grid(4))
    with pytest.raises(ValueError, match='environments'):
        buffer.append_replay_batch(make_grid(1, n_envs=3))
    for call in (lambda: buffer + buffer, lambda: buffer.__iadd__(buffer), lambda: buffer.append(None, None),
                 lambda: buffer.parse(), lambda: buffer.to_backend('torch'), lambda: buffer.get_view(slice(0, 2)),
                 lambda: buffer.flatten(), lambda: buffer.n_episodes, lambda: buffer.n_absorbing_episodes):
        with pytest.raises(NotImplementedError):
            call()

    buffer.clear()

    assert len(buffer) == 0 and not buffer.full and buffer.write_head == 0 and not buffer.stored(np.arange(6)).any()
