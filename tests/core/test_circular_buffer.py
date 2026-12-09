import numpy as np
import pytest
import torch

from mushroom_rl.core import MDPInfo, AgentInfo, Dataset
from mushroom_rl.core.circular_buffer import CircularBuffer, SequentialCircularBuffer, VectorizedCircularBuffer
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.core.spaces import Box


def make_block(states, lasts, rewards=None, continuing=False):
    n = len(states)
    states = np.array(states, dtype=float)[:, None]
    rewards = np.zeros(n) if rewards is None else np.array(rewards, dtype=float)
    return Dataset.from_array(states, np.zeros((n, 1)), rewards, states + 0.5, np.zeros(n, dtype=bool),
                              np.array(lasts, dtype=bool), continuing=continuing)


def make_wrapped_buffer():
    first = make_block([10, 11, 12], [False, False, True], rewards=[1, 1, 1])
    second = make_block([20, 21, 22, 23], [False, False, False, True], rewards=[2, 2, 2, 2])
    buffer = CircularBuffer(first._dataset_info, 5)
    buffer.append(first)
    buffer.append(second)
    return buffer


def make_open_buffer():
    buffer = make_wrapped_buffer()
    buffer.append(make_block([30], [False]))
    return buffer


def make_flattened_block():
    info = DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                          horizon=100, gamma=0.5, state_shape=(1,), state_dtype=np.float64,
                          action_shape=(1,), action_dtype=np.float64, policy_state_shape=None, n_envs=2)
    grid = VectorizedDataset(info, n_steps=2)
    for t in range(2):
        values = 10. * np.arange(2) + t
        step = (values[:, None], np.zeros((2, 1)), np.zeros(2), values[:, None] + 0.5, np.zeros(2, dtype=bool),
                np.zeros(2, dtype=bool))
        grid.append_vectorized(step, {}, np.ones(2, dtype=bool))
    return grid.flatten()


def test_append():
    first = make_block([10, 11, 12], [False, False, True])
    second = make_block([20, 21, 22, 23], [False, False, False, True])
    buffer = CircularBuffer(first._dataset_info, 5)

    buffer.append(first)
    buffer.append(second)

    assert np.array_equal(buffer.state[:, 0], np.array([22., 23., 12., 20., 21.]))
    assert np.array_equal(buffer.last, np.array([False, True, True, False, False]))
    assert buffer.write_head == 2 and buffer.full and len(buffer) == 5


def test_append_empty():
    buffer = CircularBuffer(make_block([0], [False])._dataset_info, 4)
    buffer.append(make_block([0, 1], [False, False]))

    positions, written, start = buffer.append(make_block([], []))

    assert len(positions) == 0 and written is None and start == 2
    assert buffer.write_head == 2 and np.array_equal(buffer.last, np.array([False, False]))

    buffer.append(make_block([2], [True], continuing=True))

    assert np.array_equal(buffer.state[:, 0], np.array([0., 1., 2.]))
    assert np.array_equal(buffer.last, np.array([False, False, True]))


def test_unsupported():
    source = make_wrapped_buffer()
    buffer = CircularBuffer(source._dataset_info, 8)
    block = make_block([0, 1], [False, True])

    with pytest.raises(AssertionError):
        block.append_batch(source)
    with pytest.raises(AssertionError):
        buffer.append(source)
    with pytest.raises(AssertionError):
        block + source
    with pytest.raises(AssertionError):
        block += source

    calls = [
        lambda: CircularBuffer.append(None, None),
        lambda: CircularBuffer.clear(None),
        lambda: CircularBuffer.sample(None, 1),
        lambda: CircularBuffer.is_valid_position(None, None),
        lambda: CircularBuffer(DataBufferInfo('list', 'list', None, None, 10, 0.9, (1,), float, (1,), float, None), 4),
        lambda: source.to_backend('list'),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            call()


def test_append_policy_state():
    states = np.array([[1.], [2.]])
    buffer = CircularBuffer.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                       np.array([False, True]), policy_state=np.array([[10.], [20.]]),
                                       policy_next_state=np.array([[11.], [21.]]), max_size=3)
    states = np.array([[3.], [4.]])
    block = Dataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                               np.array([False, True]), policy_state=np.array([[30.], [40.]]),
                               policy_next_state=np.array([[31.], [41.]]))

    buffer.append(block)

    assert np.array_equal(buffer.state[:, 0], np.array([4., 2., 3.]))
    assert np.array_equal(buffer.policy_state[:, 0], np.array([40., 20., 30.]))
    assert np.array_equal(buffer.policy_next_state[:, 0], np.array([41., 21., 31.]))


def test_append_open_episodes():
    buffer = make_open_buffer()
    state, last = buffer.state.copy(), buffer.last.copy()

    assert np.array_equal(buffer.last, np.array([False, True, False, False, False]))
    assert np.array_equal(buffer._layout.ring_tails, np.array([2])) and buffer.write_head == 3
    with pytest.raises(AssertionError):
        buffer.append(make_flattened_block())
    assert np.array_equal(buffer.state, state) and np.array_equal(buffer.last, last) and buffer.write_head == 3

    buffer = make_wrapped_buffer()

    with pytest.raises(ValueError):
        buffer.append(make_block([30], [True], continuing=True))
    assert buffer.write_head == 2


def test_clear():
    buffer = make_wrapped_buffer()

    buffer.clear()

    assert len(buffer) == 0 and buffer.write_head == 0 and not buffer.full

    buffer.append(make_block([10, 11, 12], [False, False, True]))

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
    buffer = CircularBuffer.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                       np.array([False, True]), policy_state=np.array([[10.], [20.]]),
                                       policy_next_state=np.array([[11.], [21.]]), max_size=3)
    states = np.array([[3.], [4.]])
    buffer.append(Dataset.from_array(states, np.zeros((2, 1)), np.zeros(2), states, np.zeros(2, dtype=bool),
                                     np.array([False, True]), policy_state=np.array([[30.], [40.]]),
                                     policy_next_state=np.array([[31.], [41.]])))

    converted = buffer.to_backend('torch')

    assert np.array_equal(buffer.state[:, 0], np.array([4., 2., 3.]))
    assert np.array_equal(buffer.policy_state[:, 0], np.array([40., 20., 30.]))
    assert torch.equal(converted.state[:, 0], torch.tensor([4., 2., 3.], dtype=converted.state.dtype))
    assert torch.equal(converted.policy_state[:, 0], torch.tensor([40., 20., 30.], dtype=converted.policy_state.dtype))
    assert torch.equal(converted.policy_next_state[:, 0],
                       torch.tensor([41., 21., 31.], dtype=converted.policy_next_state.dtype))
    with pytest.raises(NotImplementedError):
        buffer.to_backend('list')


def test_to_backend():
    buffer = make_wrapped_buffer()

    converted = buffer.to_backend('torch')

    assert buffer.to_backend('numpy') is buffer
    assert isinstance(converted, SequentialCircularBuffer) and converted.max_size == 5
    assert converted.write_head == 2 and converted.full
    assert torch.equal(converted.state[:, 0], torch.tensor([22., 23., 12., 20., 21.], dtype=converted.state.dtype))
    assert torch.equal(converted.last, torch.tensor([False, True, True, False, False]))

    converted.append(make_block([30, 31], [False, True]))

    assert torch.equal(converted.state[:, 0], torch.tensor([22., 23., 30., 31., 21.], dtype=converted.state.dtype))

    buffer = make_open_buffer()
    buffer._dataset_info.agent_backend_name = 'torch'
    state, last = buffer.state.copy(), buffer.last.copy()

    converted = buffer.to_backend('numpy')
    converted.append(make_block([30, 31], [False, True]))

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
    loaded = CircularBuffer.load(path)

    assert loaded.write_head == buffer.write_head and loaded.full == buffer.full
    assert bool((loaded._layout.ring_tails == buffer._layout.ring_tails).all())
    assert bool((loaded.state == buffer.state).all()) and bool((loaded.last == buffer.last).all())

    for dataset in (buffer, loaded):
        dataset.append(make_block([30, 31], [False, True]))

    assert bool((loaded.state == buffer.state).all()) and bool((loaded.last == buffer.last).all())


def test_from_array():
    states = np.arange(3.)[:, None]
    buffer = CircularBuffer.from_array(states, np.zeros((3, 1)), np.ones(3), states, np.zeros(3, dtype=bool),
                                       np.array([False, True, False]), max_size=5)
    continuing = CircularBuffer.from_array(states[:2], np.zeros((2, 1)), np.ones(2), states[:2],
                                           np.zeros(2, dtype=bool), np.array([False, True]), continuing=True,
                                           max_size=3)

    assert isinstance(buffer, SequentialCircularBuffer) and buffer.max_size == 5 and buffer.write_head == 3
    assert np.array_equal(buffer.last, np.array([False, True, False]))
    assert np.array_equal(buffer._layout.ring_tails, np.array([2]))
    assert continuing.max_size == 3 and not continuing.full
    assert np.array_equal(continuing.last, np.array([False, True]))
    assert len(continuing._layout.ring_tails) == 0
    with pytest.raises(ValueError):
        CircularBuffer.from_array(states, np.zeros((3, 1)), np.ones(3), states, np.zeros(3, dtype=bool),
                                  np.array([False, True, False]), max_size=2)


def test_generate():
    mdp_info = MDPInfo(Box(-np.ones(1), np.ones(1), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.9, 10)
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='numpy')

    buffer = CircularBuffer.generate(mdp_info, agent_info, 4)
    buffer.append(make_block([1], [True]))

    assert isinstance(buffer, SequentialCircularBuffer) and buffer.max_size == 4
    assert len(buffer) == 1 and buffer.write_head == 1 and not buffer.full
    assert np.array_equal(buffer.state[:, 0], np.array([1.]))

    vectorized_info = MDPInfo(Box(-np.ones(1), np.ones(1), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.9, 10,
                              n_envs=2)
    ring = CircularBuffer.generate(vectorized_info, agent_info, 8)
    ring.append(make_grid(3))

    assert isinstance(ring, VectorizedCircularBuffer) and ring.max_size == 8 and len(ring) == 3

    torch_agent_info = AgentInfo(is_episodic=False, policy_state_shape=(2,), backend='torch')
    stateful = CircularBuffer.generate(mdp_info, torch_agent_info, 4)
    stateless = CircularBuffer.generate(mdp_info, torch_agent_info, 4, store_policy_state=False)

    assert torch.is_tensor(stateful.state) and torch.is_tensor(stateful.policy_state) and not stateless.is_stateful


def make_grid_info(n_envs=2):
    return DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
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
        grid.append_vectorized(step, {}, np.ones(n_envs, dtype=bool))


def test_vectorized():
    buffer = CircularBuffer(make_grid_info(), 6)
    cells, written, start = buffer.append(make_grid(0))

    assert isinstance(buffer, VectorizedCircularBuffer)
    assert len(cells) == len(written) == 0 and start == 0 and len(buffer) == 0 and buffer.stride == 2

    grid = VectorizedDataset(make_grid_info(), n_steps=40)
    for steps in ([0, 1], [2, 3]):
        append_grid_steps(grid, steps)
        cells, written, start = buffer.append(grid.consume())
        grid.clear(keep_leftovers=True)
    positions, valid = buffer.walk_forward(np.array([2]), 3)

    assert np.array_equal(cells, [4, 5, 0, 1]) and written.all() and start == 4
    assert buffer.full and buffer.write_head == 2 and len(buffer) == 3 and buffer.size == 6
    assert np.array_equal(buffer.state[:, 0], [3., 13., 1., 11., 2., 12.])
    assert np.array_equal(positions, [[2, 4, 0, 0]]) and np.array_equal(valid, [[True, True, True, False]])
    assert buffer.to_backend('numpy') is buffer

    with pytest.raises(ValueError, match='rows'):
        buffer.append(make_grid(4))
    with pytest.raises(ValueError, match='environments'):
        buffer.append(make_grid(1, n_envs=3))
    with pytest.raises(NotImplementedError):
        buffer.to_backend('torch')

    buffer.clear()

    assert len(buffer) == 0 and not buffer.full and buffer.write_head == 0
    assert not buffer.is_valid_position(np.arange(6)).any()

    buffer.append(make_grid(2))
    positions, valid = buffer.walk_forward(np.array([2]), 3)

    assert not buffer.full
    assert np.array_equal(positions, [[2, 2, 2, 2]]) and np.array_equal(valid, [[True, False, False, False]])
