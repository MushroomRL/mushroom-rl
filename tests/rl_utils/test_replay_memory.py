import numpy as np
import pytest
import torch

from helper.arrays import assert_backend, make_array, to_numpy
from helper.cases import backend_devices
from helper.utils import TestUtils
from mushroom_rl.core import MDPInfo, AgentInfo, Dataset
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.core.spaces import Box, Discrete
from mushroom_rl.core.asymmetric_history_manager import AsymmetricHistoryManager
from mushroom_rl.core.history_manager import HistoryManager
from mushroom_rl.rl_utils.replay_memory import ReplayMemory, SequenceReplayMemory, PrioritizedReplayMemory
from mushroom_rl.rl_utils.parameters import LinearParameter
from mushroom_rl.utils import TorchUtils
from mushroom_rl.utils.priority_sampler import PrioritySampler, SumTree, PrefixSumSampler


def make_mdp_info(obs_shape, act_shape, backend='numpy', gamma=0.99, n_envs=1):
    obs_space = Box(np.full(obs_shape, -1.0), np.full(obs_shape, 1.0), obs_shape)
    act_space = Box(np.full(act_shape, -1.0), np.full(act_shape, 1.0), act_shape)
    return MDPInfo(obs_space, act_space, gamma=gamma, horizon=100, backend=backend, n_envs=n_envs)


def make_agent_info(policy_state_shape=None, backend='numpy'):
    return AgentInfo(is_episodic=False, policy_state_shape=policy_state_shape, backend=backend)


def make_dataset(n, rng, obs_shape, act_shape, policy_state_shape=None, backend='numpy', episode_ends=None):
    states = rng.randn(n, *obs_shape)
    actions = rng.randn(n, *act_shape)
    rewards = rng.randn(n)
    next_states = rng.randn(n, *obs_shape)
    absorbings = np.zeros(n)
    lasts = np.zeros(n)
    if episode_ends is None:
        lasts[-1] = 1.0
    else:
        for idx in episode_ends:
            lasts[idx] = 1.0

    policy_state = policy_next_state = None
    if policy_state_shape is not None:
        policy_state = rng.randn(n, *policy_state_shape)
        policy_next_state = rng.randn(n, *policy_state_shape)

    return (Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                               policy_state=policy_state, policy_next_state=policy_next_state,
                               backend=backend),
            states, actions, rewards, next_states, policy_state, policy_next_state)


def prioritized_cases():
    return [pytest.param(impl, *case.values, id=f'{impl.__name__}-{case.id}', marks=case.marks)
            for impl in (SumTree, PrefixSumSampler) for case in backend_devices('numpy', 'torch')
            if not (impl is SumTree and case.id == 'torch-cuda')]


def make_scalar_mdp_info(n_envs=1):
    return MDPInfo(Box(np.full(1, -1000.), np.full(1, 1000.), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.5, 100,
                   n_envs=n_envs)


def make_block(states, lasts, absorbings=None, continuing=False):
    n = len(states)
    states = np.array(states, dtype=float)[:, None]
    absorbings = np.zeros(n, dtype=bool) if absorbings is None else np.array(absorbings, dtype=bool)
    return Dataset.from_array(states, np.zeros((n, 1)), np.zeros(n), states + 0.5, absorbings,
                              np.array(lasts, dtype=bool), gamma=0.5, continuing=continuing)


def make_grid(n_envs, policy_state_shape=None):
    info = DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                          horizon=100, gamma=0.5, state_shape=(1,), state_dtype=np.float64,
                          action_shape=(1,), action_dtype=np.float64, policy_state_shape=policy_state_shape,
                          n_envs=n_envs)
    return VectorizedDataset(info, n_steps=40)


def fill_grid(grid, steps, policy_state_shape=None, ends=()):
    n_envs = 2
    for t in steps:
        values = 10. * np.arange(n_envs) + t
        lasts = np.array([(t, env) in ends for env in range(n_envs)])
        step = (values[:, None], np.zeros((n_envs, 1)), 100. * np.arange(n_envs) + t, values[:, None] + 0.5,
                np.zeros(n_envs, dtype=bool), lasts)
        if policy_state_shape is not None:
            step = step + (np.zeros((n_envs, *policy_state_shape)), np.zeros((n_envs, *policy_state_shape)))
        grid.append_vectorized(step, {}, np.ones(n_envs, dtype=bool))


def vectorized_blocks(first_steps, second_steps, policy_state_shape=None, ends=()):
    grid = make_grid(2, policy_state_shape)
    fill_grid(grid, first_steps, policy_state_shape, ends)
    first = grid.consume().flatten()
    grid.clear(keep_leftovers=True)
    fill_grid(grid, second_steps, policy_state_shape, ends)
    return first, grid.flatten()


def add_fits(rm, fits, n_steps=None, policy_state_shape=None):
    grid = make_grid(2, policy_state_shape)
    for steps in fits:
        fill_grid(grid, steps, policy_state_shape)
        rm.add(grid.consume(n_steps))
        grid.clear(keep_leftovers=True)


def windows(rm, anchors):
    return rm._history_manager.parse_history(rm._buffer, anchor_idxs=np.array(anchors)).state


def test_add():
    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(42)
    dataset, states, actions, rewards, next_states, _, _ = make_dataset(
        n, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert rm.size == 10
    assert rm.initialized

    np.random.seed(7)
    s, a, r, ss, ab, last = rm.get(4)

    expected_idxs = np.array([4, 9, 6, 3])
    s_test = np.load('tests/rl_utils/data/test_add_s.npy')
    r_test = np.load('tests/rl_utils/data/test_add_r.npy')

    assert np.allclose(s, states[expected_idxs])
    assert np.allclose(a, actions[expected_idxs])
    assert np.allclose(r, rewards[expected_idxs])
    assert np.allclose(ss, next_states[expected_idxs])
    assert np.allclose(s, s_test)
    assert np.allclose(r, r_test)

    obs_shape = (4,)
    act_shape = (2,)

    rng = np.random.RandomState(1)
    dataset, *_ = make_dataset(10, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert rm.size == 10

    rm.reset()

    assert rm.size == 0
    assert not rm._buffer.full
    assert rm._buffer.write_head == 0


def test_initialization(tmpdir):
    obs_shape = (4,)
    act_shape = (2,)

    rng = np.random.RandomState(0)
    dataset, *_ = make_dataset(10, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=20, max_size=100)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert rm.size == 10
    assert not rm.initialized

    obs_shape = (4,)
    act_shape = (2,)

    rng = np.random.RandomState(0)
    dataset, *_ = make_dataset(10, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=10, max_size=100)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert rm.size == 10
    assert rm.initialized

    mdp_info = make_mdp_info((4,), (2,))
    agent_info = make_agent_info()

    history_manager = HistoryManager.default_streams(mdp_info, agent_info)
    beta = LinearParameter(1.0, threshold_value=0.0, n=100)

    with pytest.raises(AssertionError):
        ReplayMemory(initial_size=2, max_size=50).bind(mdp_info, agent_info, history_manager, 3)
    with pytest.raises(AssertionError):
        rm = PrioritizedReplayMemory(initial_size=2, max_size=50, alpha=0.6, beta=beta)
        rm.bind(mdp_info, agent_info, history_manager, 3)
    with pytest.raises(AssertionError):
        ReplayMemory(initial_size=2, max_size=50, store_policy_state=True).bind(mdp_info, agent_info, history_manager)
    with pytest.raises(AssertionError):
        rm = PrioritizedReplayMemory(initial_size=2, max_size=50, alpha=0.6, beta=beta, store_policy_state=True)
        rm.bind(mdp_info, agent_info, history_manager)
    with pytest.raises(AssertionError):
        ReplayMemory(initial_size=3, max_size=50).get(1)

    unbound = PrioritizedReplayMemory(initial_size=2, max_size=50, alpha=0.6, beta=beta)
    with pytest.raises(AssertionError, match='bound'):
        unbound.size
    with pytest.raises(AssertionError, match='bound'):
        unbound.initialized
    with pytest.raises(AssertionError, match='bound'):
        unbound.max_priority
    with pytest.raises(AssertionError, match='bound'):
        unbound.reset()
    with pytest.raises(AssertionError, match='bound'):
        unbound.update(np.ones(1), np.zeros(1, dtype=int))

    vectorized_info = make_mdp_info((4,), (2,), n_envs=8)
    with pytest.raises(AssertionError):
        ReplayMemory(initial_size=16, max_size=50).bind(vectorized_info, agent_info, history_manager, 3)
    ReplayMemory(initial_size=17, max_size=50).bind(vectorized_info, agent_info, history_manager, 3)

    rm = ReplayMemory(initial_size=3, max_size=50)
    rm.bind(mdp_info, agent_info, history_manager, 3)

    assert not rm.initialized
    with pytest.raises(AssertionError):
        rm.bind(mdp_info, agent_info, history_manager)

    rm.save(tmpdir / 'replay_memory.msh', full_save=True)
    with pytest.raises(AssertionError):
        ReplayMemory.load(tmpdir / 'replay_memory.msh').get(1)

    rm = ReplayMemory(initial_size=3, max_size=50)
    rm.bind(mdp_info, agent_info, None)
    with pytest.raises(AssertionError):
        rm.add(dataset)


def test_wrap():
    obs_shape = (4,)
    act_shape = (2,)
    max_size = 15
    n = 10

    rng = np.random.RandomState(42)
    ds_a, states_a, _, rewards_a, next_states_a, _, _ = make_dataset(n, rng, obs_shape, act_shape)
    ds_b, states_b, _, rewards_b, next_states_b, _, _ = make_dataset(n, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=5, max_size=max_size)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(ds_a)
    rm.add(ds_b)

    assert rm._buffer.full
    assert rm.size == max_size

    assert np.allclose(rm._buffer.state[:5], states_b[5:10])
    assert np.allclose(rm._buffer.state[5:10], states_a[5:10])
    assert np.allclose(rm._buffer.state[10:15], states_b[0:5])
    assert np.allclose(rm._buffer.reward[:5], rewards_b[5:10])
    assert np.allclose(rm._buffer.next_state[10:15], next_states_b[0:5])

    obs_shape = (4,)
    act_shape = (2,)
    max_size = 10

    rng = np.random.RandomState(42)
    ds_a, states_a, _, _, _, _, _ = make_dataset(10, rng, obs_shape, act_shape)
    ds_b, states_b, _, _, _, _, _ = make_dataset(6, rng, obs_shape, act_shape)
    ds_c, states_c, _, _, _, _, _ = make_dataset(6, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=5, max_size=max_size)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(ds_a)
    rm.add(ds_b)
    rm.add(ds_c)

    assert rm._buffer.full
    assert rm.size == max_size
    assert rm._buffer.write_head == 2

    assert np.allclose(rm._buffer.state[6:10], states_c[:4])
    assert np.allclose(rm._buffer.state[:2], states_c[4:6])

    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (3,)
    max_size = 10

    rng = np.random.RandomState(42)
    ds_a, _, _, _, _, ps_a, _ = make_dataset(10, rng, obs_shape, act_shape, policy_state_shape)
    ds_b, _, _, _, _, ps_b, _ = make_dataset(6, rng, obs_shape, act_shape, policy_state_shape)
    ds_c, _, _, _, _, ps_c, _ = make_dataset(6, rng, obs_shape, act_shape, policy_state_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    rm = ReplayMemory(initial_size=5, max_size=max_size, store_policy_state=True)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(ds_a)
    rm.add(ds_b)
    rm.add(ds_c)

    assert rm._buffer.full
    assert rm.size == max_size
    assert rm._buffer.write_head == 2

    assert np.allclose(rm._buffer.policy_state[6:10], ps_c[:4])
    assert np.allclose(rm._buffer.policy_state[:2], ps_c[4:6])


def test_n_steps():
    obs_shape = (4,)
    act_shape = (2,)
    n, n_steps, gamma = 10, 3, 0.9

    rng = np.random.RandomState(0)
    states = rng.randn(n, *obs_shape)
    actions = rng.randn(n, *act_shape)
    rewards = np.ones(n)
    next_states = rng.randn(n, *obs_shape)
    absorbings = np.zeros(n)
    lasts = np.zeros(n)
    lasts[-1] = 1.0
    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts)

    mdp_info = make_mdp_info(obs_shape, act_shape, gamma=gamma)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=n_steps, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info), n_steps)
    rm.add(dataset)

    assert rm.size == n

    np.random.seed(0)
    s, a, r, ss, ab, last = rm.get(32)

    anchors = np.array([np.where(np.all(states == row, axis=1))[0][0] for row in s])

    assert set(anchors.tolist()) == set(range(n - n_steps + 1))
    assert np.allclose(r, 1.0 + gamma + gamma ** 2)
    assert np.allclose(ss, next_states[anchors + n_steps - 1])
    assert np.allclose(ab, absorbings[anchors + n_steps - 1])
    assert np.allclose(last, lasts[anchors + n_steps - 1])

    obs_shape = (1,)
    act_shape = (1,)
    history_length = 3
    n_steps = 2
    gamma = 0.9
    length = 7

    values = np.arange(length, dtype=float).reshape(-1, 1)
    next_values = values + 1
    rewards = np.ones(length)
    absorbings = np.zeros(length)
    absorbings[-1] = 1.0
    lasts = np.zeros(length)
    lasts[-1] = 1.0
    dataset = Dataset.from_array(values, np.zeros((length, 1)), rewards, next_values, absorbings, lasts)

    mdp_info = make_mdp_info(obs_shape, act_shape, gamma=gamma)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = ReplayMemory(initial_size=n_steps, max_size=50)
    rm.bind(mdp_info, agent_info, history_manager, n_steps)
    rm.add(dataset)

    np.random.seed(0)
    s, a, r, ss, ab, last = rm.get(200)
    anchors = s[:, history_length - 1, 0].astype(int)

    for anchor in range(history_length - 1, length):
        rows = anchors == anchor
        if rows.any():
            assert np.allclose(s[rows][:, :, 0], np.arange(anchor - history_length + 1, anchor + 1))

    absorbing_rows = anchors == length - 2
    assert absorbing_rows.any()
    assert np.allclose(r[absorbing_rows], 1.0 + gamma)
    assert np.allclose(ab[absorbing_rows], 1.0)
    assert np.allclose(ss[absorbing_rows][:, :, 0], np.array([length - 2, length - 1, length]))

    obs_shape = (1,)
    act_shape = (1,)
    n_steps = 3
    length = 10

    values = np.arange(length, dtype=float).reshape(-1, 1)
    rewards = np.ones(length)
    absorbings = np.zeros(length)
    absorbings[9] = 1.0
    lasts = np.zeros(length)
    lasts[4] = 1.0
    lasts[9] = 1.0
    dataset = Dataset.from_array(values, np.zeros((length, 1)), rewards, values + 1, absorbings, lasts)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=n_steps, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info), n_steps)
    rm.add(dataset)

    np.random.seed(0)
    s, a, r, ss, ab, last = rm.get(500)
    sampled = set(s[:, 0].astype(int).tolist())

    assert sampled == set(range(length)) - {3, 4}


def test_policy_state():
    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (8,)
    n = 10

    rng = np.random.RandomState(5)
    dataset, states, actions, rewards, _, policy_states, _ = make_dataset(
        n, rng, obs_shape, act_shape, policy_state_shape=policy_state_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    rm = ReplayMemory(initial_size=5, max_size=50, store_policy_state=True)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    assert rm._buffer.is_stateful

    rm.add(dataset)

    np.random.seed(7)
    batch = rm.get(4)
    s, a, r, ss, ab, last = batch
    ps = batch.policy_state

    expected_idxs = np.array([4, 9, 6, 3])
    ps_test = np.load('tests/rl_utils/data/test_policy_state.npy')

    assert np.allclose(ps, policy_states[expected_idxs])
    assert np.allclose(ps, ps_test)
    assert np.allclose(s, states[expected_idxs])

    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (3,)

    rng = np.random.RandomState(0)
    ds, *_ = make_dataset(8, rng, obs_shape, act_shape, policy_state_shape=policy_state_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    assert not rm._buffer.is_stateful

    rm.add(ds)
    assert rm.size == 8
    assert rm.get(4).policy_state is None


def test_torch():
    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(42)
    dataset, states, actions, rewards, next_states, _, _ = make_dataset(
        n, rng, obs_shape, act_shape, backend='torch')

    mdp_info = make_mdp_info(obs_shape, act_shape, backend='torch')
    agent_info = make_agent_info(backend='torch')
    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert rm.size == 10

    torch.manual_seed(7)
    s, a, r, ss, ab, last = rm.get(4)

    assert isinstance(s, torch.Tensor)

    torch.manual_seed(7)
    idxs = torch.randint(0, 10, (4,)).numpy()
    assert np.allclose(s.numpy(), states[idxs])
    assert np.allclose(r.numpy(), rewards[idxs])

    np.random.seed(42)

    obs_shape = (4, 8)
    obs_space = Box(low=0, high=255, shape=obs_shape, data_type=np.uint8)
    act_space = Discrete(3)
    mdp_info = MDPInfo(obs_space, act_space, gamma=0.99, horizon=100)
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='torch')

    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    states = np.random.randint(0, 256, (10, *obs_shape), dtype=np.uint8)
    actions = np.random.randint(0, 3, (10, 1))
    rewards = np.random.randn(10).astype(np.float32)
    next_states = np.random.randint(0, 256, (10, *obs_shape), dtype=np.uint8)
    absorbings = np.zeros(10)
    lasts = np.zeros(10)
    lasts[-1] = 1.0

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts, backend='numpy')
    rm.add(dataset)

    assert rm.initialized
    state, action, reward, next_state, absorbing, last = rm.get(5)
    assert state.dtype == torch.uint8
    assert state.shape == (5, *obs_shape)


def test_sequence():
    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (8,)
    truncation_length = 5
    n = 30

    rng = np.random.RandomState(42)
    dataset, states, actions, rewards, _, policy_states, _ = make_dataset(
        n, rng, obs_shape, act_shape, policy_state_shape=policy_state_shape,
        episode_ends=[14, 29])

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    rm = SequenceReplayMemory(initial_size=10, max_size=100, truncation_length=truncation_length)
    with pytest.raises(NotImplementedError):
        rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info), 3)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    n_samples = 2
    np.random.seed(3)
    batch = rm.get(n_samples)
    s_seq, a_seq, r_seq, ss_seq, ab_seq, last_seq = batch
    ps_seq, lengths = batch.policy_state, batch.lengths

    expected_idxs = np.array([10, 24])
    expected_lengths = [5, 5]

    assert s_seq.shape == (n_samples, truncation_length, *obs_shape)
    assert a_seq.shape == (n_samples, truncation_length, *act_shape)
    assert r_seq.shape == (n_samples,)
    assert ps_seq.shape == (n_samples, *policy_state_shape)
    assert ab_seq.dtype == bool and last_seq.dtype == bool
    assert np.array_equal(lengths, expected_lengths)

    assert np.allclose(r_seq, rm._buffer.reward[expected_idxs])

    for i, (idx, length) in enumerate(zip(expected_idxs, expected_lengths)):
        begin = idx - length + 1
        assert np.allclose(s_seq[i, :length], rm._buffer.state[begin:idx + 1])
        assert np.allclose(ps_seq[i], rm._buffer.policy_state[begin])


def test_sequence_history():
    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (8,)
    episode_length = 5

    rng = np.random.RandomState(0)
    dataset, *_ = make_dataset(10, rng, obs_shape, act_shape, policy_state_shape=policy_state_shape,
                               episode_ends=[4, 9])

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    rm = SequenceReplayMemory(initial_size=5, max_size=100, truncation_length=10)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    for seed in range(20):
        np.random.seed(seed)
        lengths = rm.get(1).lengths
        assert lengths[0] <= episode_length

    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (8,)
    truncation_length = 3
    history_length = 2
    n = 15
    n_samples = 3

    rng = np.random.RandomState(1)
    dataset, *_ = make_dataset(n, rng, obs_shape, act_shape,
                               policy_state_shape=policy_state_shape, episode_ends=[14])

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = SequenceReplayMemory(initial_size=5, max_size=100, truncation_length=truncation_length)
    rm.bind(mdp_info, agent_info, history_manager)
    rm.add(dataset)

    np.random.seed(5)
    batch = rm.get(n_samples)
    s_seq, a_seq, r_seq, ss_seq, ab_seq, last_seq = batch
    ps_seq, lengths = batch.policy_state, batch.lengths

    np.random.seed(5)
    expected_idxs = np.random.randint(0, rm.size, (n_samples,))

    assert s_seq.shape == (n_samples, truncation_length, history_length, *obs_shape)
    assert ps_seq.shape == (n_samples, *policy_state_shape)

    for k, idx in enumerate(expected_idxs):
        idx = int(idx)
        begin = max(idx - truncation_length + 1, 0)
        length = idx + 1 - begin
        assert lengths[k] == length
        assert np.allclose(s_seq[k, :length, history_length - 1], rm._buffer.state[begin:idx + 1])
        for t in range(length):
            anchor = begin + t
            if anchor - 1 >= 0:
                assert np.allclose(s_seq[k, t, 0], rm._buffer.state[anchor - 1])
            else:
                assert np.allclose(s_seq[k, t, 0], 0.0)

    obs_shape = (4,)
    act_shape = (2,)
    policy_state_shape = (8,)
    truncation_length = 4
    action_history_length = 2
    n = 15
    n_samples = 3

    rng = np.random.RandomState(2)
    dataset, *_ = make_dataset(n, rng, obs_shape, act_shape,
                               policy_state_shape=policy_state_shape, episode_ends=[14])

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, action_history_length=action_history_length)
    rm = SequenceReplayMemory(initial_size=5, max_size=100, truncation_length=truncation_length)
    rm.bind(mdp_info, agent_info, history_manager)
    rm.add(dataset)

    np.random.seed(7)
    batch = rm.get(n_samples)
    lengths = batch.lengths

    np.random.seed(7)
    expected_idxs = np.random.randint(0, rm.size, (n_samples,))

    prev_actions = batch.action_history
    assert prev_actions.shape == (n_samples, truncation_length, action_history_length, *act_shape)

    for k, idx in enumerate(expected_idxs):
        idx = int(idx)
        begin = max(idx - truncation_length + 1, 0)
        length = idx + 1 - begin
        assert lengths[k] == length
        for t in range(length):
            anchor = begin + t
            for j in range(action_history_length):
                src = anchor - (action_history_length - j)
                if src >= 0:
                    assert np.allclose(prev_actions[k, t, j], rm._buffer.action[src])
                else:
                    assert np.allclose(prev_actions[k, t, j], 0.0)


def test_sequence_critic():
    rng = np.random.RandomState(0)
    dataset, states, *_ = make_dataset(10, rng, (4,), (2,), policy_state_shape=(3,), episode_ends=[4, 9])
    mdp_info = make_mdp_info((4,), (2,))
    agent_info = make_agent_info(policy_state_shape=(3,))
    hm = AsymmetricHistoryManager.default_streams(mdp_info, agent_info, actor_indices=[0], critic_indices=[1, 2, 3])
    rm = SequenceReplayMemory(initial_size=5, max_size=100, truncation_length=3)
    rm.bind(mdp_info, agent_info, hm)
    rm.add(dataset)

    np.random.seed(0)
    batch = rm.get(4)

    assert batch.state.shape == (4, 3, 1) and batch.critic_state.shape == (4, 3, 3)
    for i in range(4):
        for t in range(3):
            if t < batch.lengths[i]:
                row = np.flatnonzero(states[:, 0] == batch.state[i, t, 0])[0]
                assert np.array_equal(batch.critic_state[i, t], states[row, 1:])
            else:
                assert not batch.critic_state[i, t].any() and not batch.state[i, t].any()

    rm = SequenceReplayMemory(initial_size=5, max_size=100, truncation_length=3)
    rm.bind(mdp_info, agent_info, AsymmetricHistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)
    batch = rm.get(2)
    assert batch.critic_state is batch.state and batch.critic_next_state is batch.next_state


@pytest.mark.parametrize('backend, device', backend_devices('numpy', 'torch'))
def test_sequence_lengths(backend, device):
    TorchUtils.set_default_device(device or 'cpu')
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=(2,), backend=backend, device=device)
    mdp_info = make_mdp_info((1,), (1,), backend=backend)
    rm = SequenceReplayMemory(initial_size=1, max_size=20, truncation_length=3)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    dataset, *_ = make_dataset(10, np.random.RandomState(0), (1,), (1,), policy_state_shape=(2,), backend=backend)
    rm.add(dataset)

    np.random.seed(0)
    torch.manual_seed(0)
    batch = rm.get(4)

    assert_backend(batch.state, backend, device)
    assert_backend(batch.lengths, backend, None if backend == 'numpy' else 'cpu')
    assert batch.lengths.shape == (4,)


def test_sequence_write_head():
    obs_shape = (1,)
    act_shape = (1,)
    policy_state_shape = (2,)
    history_length = 2
    truncation_length = 3
    max_size = 6

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info(policy_state_shape=policy_state_shape)
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = SequenceReplayMemory(initial_size=1, max_size=max_size, truncation_length=truncation_length)
    rm.bind(mdp_info, agent_info, history_manager)

    for v in range(9):
        s = np.array([[float(v)]])
        rm.add(Dataset.from_array(s, np.zeros((1, 1)), np.zeros(1), s + 0.5, np.zeros(1), np.zeros(1),
                                  policy_state=np.zeros((1, *policy_state_shape)),
                                  policy_next_state=np.zeros((1, *policy_state_shape)), backend='numpy',
                                  continuing=v > 0))

    assert rm._buffer.full
    assert rm._buffer.write_head == 3

    np.random.seed(0)
    batch = rm.get(200)
    s_seq, a_seq, r_seq, ss_seq, ab_seq, last_seq = batch
    lengths = batch.lengths

    for k, length in enumerate(lengths):
        current = s_seq[k, :length, history_length - 1, 0]
        assert np.allclose(current[1:] - current[:-1], 1.0)
        assert np.allclose(s_seq[k, :length, 1, 0] - s_seq[k, :length, 0, 0], 1.0)
        assert not np.any(current == 3.0)


def test_streams():
    mdp_info = make_mdp_info((4,), (2,))
    agent_info = make_agent_info()

    identity = HistoryManager.default_streams(mdp_info, agent_info, history_length=1)
    assert identity.history_length == 1
    assert not identity.uses_action
    assert identity.max_reach == 0

    assert HistoryManager.default_streams(mdp_info, agent_info, history_length=3).history_length == 3
    assert HistoryManager.default_streams(mdp_info, agent_info, action_history_length=1).uses_action
    assert HistoryManager.default_streams(mdp_info, agent_info, action_history_length=2).action_history_length == 2

    obs_shape = (2,)
    act_shape = (1,)
    n_steps, gamma, n = 3, 0.9, 8

    mdp_info = make_mdp_info(obs_shape, act_shape, gamma=gamma)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info)

    reward = np.ones(n)
    absorbing = np.zeros(n)
    absorbing[7] = 1.0
    last = np.zeros(n)
    last[4] = 1.0
    last[7] = 1.0

    valid = history_manager.nstep_valid(absorbing, last, n_steps_return=n_steps)
    reduced_reward, anchor, endpoint = history_manager.build_nstep_return(
        reward, absorbing, last, gamma=gamma, n_steps_return=n_steps)

    full_return = 1.0 + gamma + gamma ** 2
    assert np.array_equal(valid, np.array([True, True, True, False, False, True, True, True]))
    assert np.array_equal(anchor, np.array([0, 1, 2, 5, 6, 7]))
    assert np.array_equal(endpoint, np.array([2, 3, 4, 7, 7, 7]))
    assert np.allclose(reduced_reward, np.array([full_return, full_return, full_return, full_return,
                                                 1.0 + gamma, 1.0]))

    obs_shape = (2,)
    act_shape = (1,)
    size = 20

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info)

    rng = np.random.RandomState(0)
    reward = rng.randn(size)
    last = np.zeros(size)
    last[np.array([4, 9, 10, 17])] = 1.0
    absorbing = np.zeros(size)
    absorbing[np.array([9, 17])] = 1.0
    anchor_idxs = np.arange(size)

    for n_steps in [1, 2, 3, 5]:
        for gamma in [1.0, 0.9]:
            reduced, anchor, endpoint = history_manager.build_nstep_return(
                reward, absorbing, last, gamma=gamma, n_steps_return=n_steps)
            reduced_buf, anchor_buf, endpoint_buf = history_manager.build_nstep_return(
                reward, absorbing, last, anchor_idxs, gamma, n_steps)
            assert np.array_equal(anchor, anchor_buf)
            assert np.array_equal(endpoint, endpoint_buf)
            assert np.array_equal(reduced, reduced_buf)

    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(0)
    dataset, *_ = make_dataset(n, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=3)
    history_manager.add_stream('command', length=2, shape=(1,), dtype=float)

    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, history_manager)
    rm.add(dataset)

    np.random.seed(0)
    batch = rm.get(4)

    assert batch.state.shape == (4, 3, *obs_shape)


def test_prioritized():
    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(11)
    dataset, states, actions, rewards, next_states, _, _ = make_dataset(n, rng, obs_shape, act_shape)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=5, max_size=50, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset, np.ones(n))

    assert rm.initialized
    assert np.isclose(rm._sampler.total_priority, 10.0)

    np.random.seed(3)
    batch = rm.get(4)
    s, a, r, ss, ab, last = batch
    idxs, importance_sampling_weights = batch.idxs, batch.weights

    assert np.allclose(importance_sampling_weights, 1.0)

    s_test = np.load('tests/rl_utils/data/test_prioritized_s.npy')
    r_test = np.load('tests/rl_utils/data/test_prioritized_r.npy')

    assert np.allclose(s, s_test)
    assert np.allclose(r, r_test)

    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(11)
    dataset, *_ = make_dataset(n, rng, obs_shape, act_shape)
    dataset2, *_ = make_dataset(n, rng, obs_shape, act_shape)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=1, max_size=50, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset)

    assert np.isclose(rm.max_priority, 1.0)
    assert np.isclose(rm._sampler.total_priority, 10.0)

    np.random.seed(3)
    idxs = rm.get(4).idxs
    rm.update(np.full(4, 5.0), idxs)

    expected_max = (5.0 + 0.01) ** 0.6
    assert np.isclose(rm.max_priority, expected_max)

    total_before = rm._sampler.total_priority
    rm.add(dataset2)

    assert np.isclose(rm._sampler.max_priority, expected_max)
    assert np.isclose(rm._sampler.total_priority, total_before + n * expected_max)

    obs_shape = (4,)
    act_shape = (2,)
    n = 10

    rng = np.random.RandomState(11)
    dataset, *_ = make_dataset(n, rng, obs_shape, act_shape)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=1, max_size=50, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(dataset, np.ones(n))

    np.random.seed(3)
    idxs = rm.get(4).idxs

    errors = np.array([0.5, 0.1, 0.3, 0.8])
    rm.update(errors, idxs)

    new_priorities = (np.abs(errors) + 0.01) ** 0.6
    expected_total = 10.0 - 4.0 + np.sum(new_priorities)
    assert np.isclose(rm._sampler.total_priority, expected_total)

    obs_shape = (4,)
    act_shape = (2,)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=10, max_size=50, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    assert rm.max_priority == 1.0

    obs_shape = (4,)
    act_shape = (2,)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=1, max_size=50, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    rng = np.random.RandomState(99)
    dataset, *_ = make_dataset(5, rng, obs_shape, act_shape)
    rm.add(dataset, np.array([1.0, 3.0, 0.5, 1.5, 1.0]))

    assert rm.initialized
    assert np.isclose(rm.max_priority, 3.0)

    mdp_info = make_scalar_mdp_info(n_envs=2)
    rm = PrioritizedReplayMemory(initial_size=1, max_size=20, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    fill_grid(grid, [0, 1])
    rm.add(grid.consume(3), np.array([[1., 2.], [3., 4.]]))
    with pytest.raises(AssertionError):
        rm.add(grid.consume(), np.array([5.]))

    assert np.allclose(rm._sampler.priorities(np.arange(4)), [1., 2., 3., 0.])


def test_prioritized_history():
    obs_shape = (1,)
    act_shape = (1,)
    history_length = 3
    max_size = 5

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)

    beta = LinearParameter(1.0, threshold_value=0.0, n=100)
    rm = PrioritizedReplayMemory(initial_size=1, max_size=max_size, alpha=0.6, beta=beta)
    rm.bind(mdp_info, agent_info, history_manager)

    for v in range(8):
        s = np.array([[float(v)]])
        rm.add(Dataset.from_array(s, np.zeros((1, 1)), np.zeros(1), s + 0.5, np.zeros(1), np.zeros(1),
                                  backend='numpy', continuing=v > 0), np.ones(1))

    assert rm._buffer.full
    assert rm._buffer.write_head == 3

    masked = rm._sampler._masked_priorities != rm._sampler._priorities
    assert masked[3]
    assert masked[4]

    np.random.seed(0)
    batch = rm.get(200)
    s, a, r, ss, ab, last = batch

    assert np.allclose(s[:, 1:, 0] - s[:, :-1, 0], 1.0)

    anchors = s[:, history_length - 1, 0]
    assert not np.any(np.isin(anchors, [3.0, 4.0]))


@pytest.mark.parametrize('impl, backend, device', prioritized_cases())
def test_prioritized_backends(impl, backend, device, monkeypatch):
    if impl is SumTree:
        monkeypatch.setitem(PrioritySampler.PREFIX_SUM_MAX_SIZE, backend, 0)

    def array(data):
        return make_array(backend, data, device)

    history_length = 3
    max_size = 5

    mdp_info = make_mdp_info((1,), (1,), backend=backend)
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend=backend, device=device)
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = PrioritizedReplayMemory(initial_size=1, max_size=max_size, alpha=0.6, beta=1.)
    rm.bind(mdp_info, agent_info, history_manager)

    assert type(rm._sampler) is impl

    for v in range(8):
        s = array([[float(v)]])
        rm.add(Dataset.from_array(s, array([[0.]]), array([0.]), s + 0.5, array([False]), array([False]),
                                  backend=backend, device=device, continuing=v > 0))

    np.random.seed(0)
    torch.manual_seed(0)
    batch = rm.get(200)
    s, a, r, ss, ab, last = batch
    idxs, importance_sampling_weights = batch.idxs, batch.weights

    assert_backend(idxs, backend, device)
    assert_backend(importance_sampling_weights, backend, device)
    assert importance_sampling_weights.dtype == (torch.float32 if backend == 'torch' else np.float64)
    assert set(to_numpy(idxs).tolist()) == {0, 1, 2}
    assert np.allclose(to_numpy(s)[:, history_length - 1, 0], to_numpy(rm._buffer.state)[to_numpy(idxs), 0])
    assert np.allclose(to_numpy(importance_sampling_weights), 1.0)

    rm.update(array(np.full(200, 2.0)), idxs)

    assert np.isclose(to_numpy(rm.max_priority), 2.01 ** 0.6)
    assert np.isclose(to_numpy(rm._sampler.total_priority), 3 * 2.01 ** 0.6)


def test_history():
    obs_shape = (4,)
    act_shape = (2,)
    n = 10
    history_length = 4

    rng = np.random.RandomState(42)
    dataset, states, actions, rewards, next_states, _, _ = make_dataset(n, rng, obs_shape, act_shape)

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = ReplayMemory(initial_size=5, max_size=50)
    rm.bind(mdp_info, agent_info, history_manager)
    rm.add(dataset)

    np.random.seed(7)
    s, a, r, ss, ab, last = rm.get(4)

    expected_idxs = np.array([4, 9, 6, 3])

    assert s.shape == (4, history_length, *obs_shape)
    assert ss.shape == (4, history_length, *obs_shape)
    assert a.shape == (4, *act_shape)
    assert np.allclose(s[:, history_length - 1], states[expected_idxs])
    assert np.allclose(ss[:, history_length - 1], next_states[expected_idxs])

    obs_shape = (1,)
    act_shape = (1,)
    history_length = 3
    max_size = 5

    mdp_info = make_mdp_info(obs_shape, act_shape)
    agent_info = make_agent_info()
    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=history_length)
    rm = ReplayMemory(initial_size=1, max_size=max_size)
    rm.bind(mdp_info, agent_info, history_manager)

    for v in range(8):
        s = np.array([[float(v)]])
        rm.add(Dataset.from_array(s, np.zeros((1, 1)), np.zeros(1), s + 0.5, np.zeros(1), np.zeros(1),
                                  backend='numpy', continuing=v > 0))

    assert rm._buffer.full
    assert rm._buffer.write_head == 3

    np.random.seed(0)
    s, a, r, ss, ab, last = rm.get(200)

    assert np.allclose(s[:, 1:, 0] - s[:, :-1, 0], 1.0)

    anchors = s[:, history_length - 1, 0]
    assert not np.any(np.isin(anchors, [3.0, 4.0]))

    idxs = np.arange(max_size)
    for v in (8., 9.):
        rm.add(Dataset.from_array(np.array([[v]]), np.zeros((1, 1)), np.zeros(1), np.array([[v + .5]]), np.zeros(1),
                                  np.zeros(1), backend='numpy', continuing=True))
        np.random.seed(1)
        drawn = rm._sample_idxs(50)
        np.random.seed(1)
        allowed = idxs[~rm._compute_mask(idxs)]

        assert np.array_equal(drawn, allowed[np.random.randint(0, len(allowed), 50)])


def test_blocks():
    history_manager = HistoryManager.default_streams(make_scalar_mdp_info(), make_agent_info(), history_length=3)
    rm = ReplayMemory(initial_size=3, max_size=100)
    rm.bind(make_scalar_mdp_info(), make_agent_info(), history_manager, 3)

    rm.add(make_block([1, 2, 3, 4, 5, 7, 8], [False, False, False, False, True, False, False],
                      absorbings=[False, False, False, False, True, False, False]))
    rm.add(make_block([10, 11, 12, 13, 14], [False] * 5))

    assert np.array_equal(rm._buffer.last, np.array([False, False, False, False, True, False, True,
                                                     False, False, False, False, False]))
    assert np.array_equal(windows(rm, [5, 7])[:, :, 0], np.array([[0., 0., 7.], [0., 0., 10.]]))
    assert np.array_equal(rm._compute_mask(np.arange(12)),
                          np.array([False, False, False, False, False, True, True, False, False, False, True, True]))

    history_manager = HistoryManager.default_streams(make_scalar_mdp_info(), make_agent_info(), history_length=3)
    rm = ReplayMemory(initial_size=1, max_size=100)
    rm.bind(make_scalar_mdp_info(), make_agent_info(), history_manager)

    rm.add(make_block([1, 2, 3], [False, False, False]))
    rm.add(make_block([4, 5], [False, False], continuing=True))

    assert not rm._buffer.last[2]
    assert np.array_equal(windows(rm, [3])[:, :, 0], np.array([[2., 3., 4.]]))

    history_manager = HistoryManager.default_streams(make_scalar_mdp_info(), make_agent_info(), history_length=3)
    rm = ReplayMemory(initial_size=1, max_size=100)
    rm.bind(make_scalar_mdp_info(), make_agent_info(), history_manager)

    rm.add(make_block([1, 2, 3], [False, False, False]))
    rm.add(make_block([], []))
    rm.add(make_block([4, 5], [False, False], continuing=True))

    assert rm.size == 5 and not rm._buffer.last[2]
    assert np.array_equal(windows(rm, [3])[:, :, 0], np.array([[2., 3., 4.]]))

    mdp_info = make_scalar_mdp_info(n_envs=2)
    history_manager = HistoryManager.default_streams(mdp_info, make_agent_info(), history_length=3)
    rm = ReplayMemory(initial_size=3, max_size=100)
    rm.bind(mdp_info, make_agent_info(), history_manager, 2)
    add_fits(rm, [[0, 1], [2]])
    state, action, reward, *_ = rm._assemble_batch(np.array([2, 3]))

    assert np.array_equal(rm._buffer.state[:6, 0], np.array([0., 10., 1., 11., 2., 12.]))
    assert np.array_equal(windows(rm, [1, 4, 5])[:, :, 0], np.array([[0., 0., 10.], [0., 1., 2.], [10., 11., 12.]]))
    assert np.array_equal(rm._compute_mask(np.arange(6)), np.array([False, False, False, False, True, True]))
    assert np.array_equal(reward, np.array([2., 152.]))
    assert np.array_equal(state[:, :, 0], np.array([[0., 0., 1.], [0., 10., 11.]]))

    mdp_info = make_scalar_mdp_info()
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=1, max_size=5)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    rm.add(make_block([0, 1, 2], [False, False, False]))
    with pytest.raises(ValueError):
        rm.add(make_block(np.arange(3, 9), [False] * 6, continuing=True))

    assert rm.size == 3 and rm._buffer.write_head == 3
    assert np.array_equal(rm._buffer.state[:3, 0], np.array([0., 1., 2.]))


def test_vectorized(tmpdir):
    mdp_info = make_scalar_mdp_info(n_envs=2)
    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    fill_grid(grid, [0, 1])
    rm.add(grid.consume(3))
    grid.clear(keep_leftovers=True)
    np.random.seed(0)

    assert rm.size == 4 and np.array_equal(rm._buffer._layout.valid[:4], np.array([True, True, True, False]))
    assert set(rm._sample_idxs(100).tolist()) == {0, 1}

    fill_grid(grid, [2])
    rm.add(grid.consume())
    positions, valid = rm._buffer.walk_back(np.array([5]), 2)

    assert rm.size == 6 and np.array_equal(rm._buffer.state[:6, 0], np.array([0., 10., 1., 11., 2., 12.]))
    assert np.array_equal(positions, np.array([[5, 3, 1]])) and valid.all()
    assert set(rm._sample_idxs(200).tolist()) == set(range(6))

    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    for t, mask in enumerate([[True, True], [True, False]]):
        step = (np.array([[t], [10. + t]]), np.zeros((2, 1)), np.zeros(2), np.array([[t], [10. + t]]) + .5,
                np.zeros(2, dtype=bool), np.array([False, False]))
        grid.append_vectorized(step, {}, np.array(mask))
    rm.add(grid.consume())

    assert rm._buffer.sample(5) is None
    assert np.array_equal(rm._compute_mask(np.arange(4)), np.array([False, False, False, True]))
    assert not set(rm._sample_idxs(100).tolist()) & {3}

    fresh = make_grid(2)
    fill_grid(fresh, [5])
    rm.add(fresh.consume())

    assert np.array_equal(rm._buffer.last[:6], np.array([False, True, True, False, False, False]))

    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    fill_grid(grid, [0, 1])
    rm.add(grid.consume(3))
    fresh = make_grid(2)
    fill_grid(fresh, [5])
    rm.add(fresh.consume())

    assert rm._buffer.sample(5) is None
    assert set(rm._sample_idxs(200).tolist()) == {0, 1, 2, 4, 5}

    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    fill_grid(grid, [0, 1, 2])
    rm.add(grid.consume(3))
    grid.clear(keep_leftovers=True)
    rm.add(grid.consume())

    assert rm.size == 6 and rm._buffer._layout.valid[:6].all()
    assert np.array_equal(rm._buffer.state[:6, 0], np.array([0., 10., 1., 11., 2., 12.]))
    assert rm._buffer.sample(5) is not None

    selected = make_grid(2)
    fill_grid(selected, [0, 1, 2], ends=[(0, 0)])
    grid = make_grid(2)
    fill_grid(grid, [0, 1])
    first = grid.consume(3)
    grid.clear(keep_leftovers=True)
    fill_grid(grid, [2])
    second = grid.consume()
    for partial, stored in [(selected.select_first_episodes(1), {0}), (first + second, {0, 1, 2, 5, 6, 7}),
                            (first[0:2], {0, 1, 2}), (second, {1, 2, 3})]:
        rm = ReplayMemory(initial_size=1, max_size=20)
        rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
        rm.add(partial)

        assert rm._buffer.sample(5) is None and set(rm._sample_idxs(200).tolist()) == stored

    history_manager = HistoryManager.default_streams(mdp_info, agent_info, history_length=3)
    rm = ReplayMemory(initial_size=1, max_size=6)
    rm.bind(mdp_info, agent_info, history_manager)
    add_fits(rm, [[0, 1], [2, 3]])

    assert rm._buffer.full and rm._buffer.write_head == 2
    assert np.array_equal(rm._buffer.state[:, 0], np.array([3., 13., 1., 11., 2., 12.]))
    assert np.array_equal(windows(rm, [0, 1])[:, :, 0], np.array([[1., 2., 3.], [11., 12., 13.]]))
    assert np.array_equal(rm._compute_mask(np.arange(6)), np.array([False, False, True, True, True, True]))
    assert np.array_equal(rm._buffer.history_cut(np.arange(6), 2),
                          np.array([False, False, True, True, True, True]))
    assert set(rm._sample_idxs(200).tolist()) == {0, 1}

    rm = ReplayMemory(initial_size=3, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info), 2)
    add_fits(rm, [[0, 1, 2], [3, 4, 5, 6]])
    _, _, reward, *_ = rm._assemble_batch(np.array([4, 5]))

    assert np.array_equal(reward, np.array([3.5, 153.5]))

    rm = PrioritizedReplayMemory(initial_size=1, max_size=20, alpha=1., beta=1.)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    grid = make_grid(2)
    fill_grid(grid, [0, 1])
    rm.add(grid.consume(3))
    grid.clear(keep_leftovers=True)

    assert np.array_equal(rm._sampler._masked_priorities[:4], np.array([1., 1., 1., 0.]))

    rm.update(np.array([5.]), np.array([2]))
    fill_grid(grid, [2])
    rm.add(grid.consume())

    assert np.allclose(rm._sampler._priorities[:6], np.array([1., 1., 5.01, 5.01, 5.01, 5.01]))

    policy_state_shape = (1,)
    agent_info = make_agent_info(policy_state_shape)
    rm = SequenceReplayMemory(initial_size=1, max_size=100, truncation_length=3)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    add_fits(rm, [[0, 1], [2]], policy_state_shape=policy_state_shape)
    np.random.seed(1)
    batch = rm.get(40)

    sequences = {tuple(batch.state[k, :length, 0]) for k, length in enumerate(batch.lengths)}
    assert sequences == {(0.,), (0., 1.), (0., 1., 2.), (10.,), (10., 11.), (10., 11., 12.)}

    agent_info = make_agent_info()
    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    picked = make_grid(2)
    fill_grid(picked, [0, 1, 2])
    rm.add(picked[np.array([0, 2])])

    assert np.array_equal(rm._buffer.last[:4], np.array([True, True, False, False]))

    rm = ReplayMemory(initial_size=1, max_size=20)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    add_fits(rm, [[0, 1], [2]], n_steps=3)
    rm.save(tmpdir / 'vectorized.msh', full_save=True)
    loaded = ReplayMemory.load(tmpdir / 'vectorized.msh')
    loaded.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))

    assert TestUtils.eq_replay_memory(rm, loaded)


def test_joined_blocks():
    first, second = vectorized_blocks([0, 1], [2, 3])

    joined = first + second

    assert np.array_equal(joined.state[:, 0], np.array([0., 1., 2., 3., 10., 11., 12., 13.]))
    assert np.array_equal(joined.reward, np.array([0., 1., 2., 3., 100., 101., 102., 103.]))
    assert np.array_equal(joined.last_or_boundary, np.array([False, False, False, True, False, False, False, True]))
    assert joined._layout.open_tails.tolist() == [3, 7]

    in_place = first.copy()
    in_place.reserve(16)
    in_place += second

    assert np.array_equal(in_place.state[:, 0], joined.state[:, 0])
    assert np.array_equal(in_place.last_or_boundary, joined.last_or_boundary)

    history_manager = HistoryManager.default_streams(make_scalar_mdp_info(), make_agent_info(), history_length=3)
    rm = ReplayMemory(initial_size=2, max_size=100)
    rm.bind(make_scalar_mdp_info(), make_agent_info(), history_manager)
    first, second = vectorized_blocks([0, 1], [2, 3])

    with pytest.raises(AssertionError):
        rm.add(first + second)
    assert rm.size == 0

    grid = make_grid(2)
    fill_grid(grid, [0, 1, 2])

    grid[0:2].flatten()

    assert np.array_equal(grid.mask, np.ones((3, 2), dtype=bool))

    grid = make_grid(2)
    fill_grid(grid, [0, 1, 2])

    joined = grid.consume(2).copy()
    joined += grid.consume()

    assert len(joined) == 4
    assert np.array_equal(joined.mask, np.array([[True, True], [False, False], [True, True], [True, True]]))

    mdp_info = make_scalar_mdp_info()
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=2, max_size=100, alpha=1., beta=1.)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    first, second = vectorized_blocks([0, 1], [2, 3], ends={(1, 0), (3, 0)})
    joined = first + second

    rm.add(joined, p=joined.state[:, 0] + 1.)

    assert np.array_equal(rm._buffer.state[:rm.size, 0], np.array([0., 1., 10., 11., 12., 13., 2., 3.]))
    assert np.array_equal(rm._sampler._priorities[:8], np.array([1., 2., 11., 12., 13., 14., 3., 4.]))
    assert rm._buffer.last[5] and len(rm._buffer._layout.ring_tails) == 0

    mdp_info = make_scalar_mdp_info()
    agent_info = make_agent_info()
    rm = PrioritizedReplayMemory(initial_size=2, max_size=100, alpha=1., beta=1.)
    rm.bind(mdp_info, agent_info, HistoryManager.default_streams(mdp_info, agent_info))
    rm.add(make_block([1, 2, 3], [False, False, False]), p=np.array([1., 2., 3.]))
    priorities, masked_priorities = rm._sampler._priorities.copy(), rm._sampler._masked_priorities.copy()

    rm.add(make_block([], []))

    assert rm.size == 3 and np.array_equal(rm._sampler._priorities, priorities)
    assert np.array_equal(rm._sampler._masked_priorities, masked_priorities)

    rm.add(make_block([4], [True], continuing=True), p=np.array([4.]))

    assert rm.size == 4 and not rm._buffer.last[2]
    assert np.array_equal(rm._sampler._priorities[:4], np.array([1., 2., 3., 4.]))
