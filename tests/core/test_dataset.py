import numpy as np
import pytest
import torch

from helper.cases import needs_cuda
from helper.dummies import DummyAgent, ZeroPolicy

from mushroom_rl.core import AgentInfo, Core, Dataset, EnvInfo, StreamDataset, VectorizedDataset, \
    VectorizedEnvironment
from mushroom_rl.core.spaces import Box
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.extra_info import ExtraInfo
from mushroom_rl.algorithms.value import SARSA
from mushroom_rl.environments import GridWorld
from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.policy import EpsGreedy, StatefulPolicy

from mushroom_rl.core._impl.layout import CodedLayout, EpisodeLayout, StreamLayout
from mushroom_rl.core._impl.history_state import HistoryState


def generate_dataset(env, n_episodes):
    epsilon = Parameter(value=0.)
    alpha = Parameter(value=0.)
    pi = EpsGreedy(epsilon=epsilon)

    agent = SARSA(env.info, pi, alpha)
    core = Core(agent, env)

    return core.evaluate(n_episodes=n_episodes)


def test_dataset():
    np.random.seed(42)
    env = GridWorld.from_size(3, 3, (2, 2), goal_reward=10.)
    dataset = generate_dataset(env, 10)

    assert dataset.n_episodes == 10
    assert dataset.n_absorbing_episodes == 10

    J = dataset.compute_J(env.info.gamma)
    J_test = np.load('tests/core/data/test_dataset.npy')
    assert np.allclose(J, J_test)

    L = dataset.episodes_length
    L_test = np.array([15, 42, 49, 5, 6, 77, 51, 13, 65, 94])
    assert np.array_equal(L, L_test)

    dataset_ep = dataset.select_first_episodes(3)
    J = dataset_ep.compute_J(env.info.gamma)
    assert np.allclose(J, J_test[:3])

    L = dataset_ep.episodes_length
    assert np.allclose(L, L_test[:3])
    with pytest.raises(IndexError):
        dataset.select_first_episodes(11)

    samples = dataset.select_random_samples(2)
    s, a, r, ss, ab, last = samples.parse()
    s_test = np.array([[5.], [2.]])
    a_test = np.array([[1.], [1.]])
    r_test = np.array([10., 0.])
    ss_test = np.array([[8], [5]])
    ab_test = np.array([1., 0.])
    last_test = np.ones(2)
    assert np.array_equal(s, s_test)
    assert np.array_equal(a, a_test)
    assert np.array_equal(r, r_test)
    assert np.array_equal(ss, ss_test)
    assert np.array_equal(ab, ab_test)
    assert np.array_equal(last, last_test)

    s0 = dataset.get_init_states()
    s0_test = np.zeros((10, 1))
    assert np.array_equal(s0, s0_test)

    index = np.sum(L_test[:3]) + L_test[3]//2
    metrics = dataset[:index].compute_metrics(env.info.gamma)
    assert metrics['min_J'] == 0.0636268544113595
    assert metrics['max_J'] == 2.287679245496101
    assert metrics['mean_J'] == 0.8281113487934574
    assert metrics['median_J'] == 0.13302794647291147
    assert metrics['n_episodes'] == 3


def test_from_array_backends():
    np.random.seed(42)

    env = GridWorld.from_size(3, 3, (2, 2), goal_reward=10.)
    dataset = generate_dataset(env, 5)

    parsed = tuple(dataset.parse())
    parsed_torch = (torch.from_numpy(array) for array in parsed)

    new_numpy_dataset = Dataset.from_array(*parsed, gamma=env.info.gamma)
    new_list_dataset = Dataset.from_array(*parsed, gamma=env.info.gamma, backend='list')
    new_torch_dataset = Dataset.from_array(*parsed, gamma=env.info.gamma, backend='torch')

    assert vars(dataset).keys() == vars(new_numpy_dataset).keys()
    assert vars(dataset).keys() == vars(new_list_dataset).keys()
    assert vars(dataset).keys() == vars(new_torch_dataset).keys()

    assert new_numpy_dataset.n_episodes == dataset.n_episodes
    assert new_list_dataset.n_episodes == dataset.n_episodes
    assert new_torch_dataset.n_episodes == dataset.n_episodes
    assert new_numpy_dataset.n_absorbing_episodes == dataset.n_absorbing_episodes
    assert new_list_dataset.n_absorbing_episodes == dataset.n_absorbing_episodes
    assert new_torch_dataset.n_absorbing_episodes == dataset.n_absorbing_episodes

    for array_1, array_2 in zip(parsed, new_numpy_dataset.parse()):
        assert np.array_equal(array_1, array_2)

    for array_1, array_2 in zip(parsed, new_list_dataset.parse(to='numpy')):
        assert np.array_equal(array_1, array_2)

    for array_1, array_2 in zip(parsed_torch, new_torch_dataset.parse(to='torch')):
        assert torch.equal(array_1, array_2)

    np.random.seed(42)

    env = GridWorld.from_size(3, 3, (2, 2), goal_reward=10.)
    dataset = generate_dataset(env, 5)

    parsed = tuple(dataset.parse())
    list_dataset = Dataset.from_array(*parsed, gamma=env.info.gamma, backend='list')

    assert np.allclose(list_dataset.compute_J(), dataset.compute_J())
    assert np.allclose(list_dataset.compute_J(env.info.gamma), dataset.compute_J(env.info.gamma))

    metrics_numpy = dataset.compute_metrics(env.info.gamma)
    metrics_list = list_dataset.compute_metrics(env.info.gamma)

    assert metrics_list.keys() == metrics_numpy.keys()
    for name in metrics_numpy:
        assert np.allclose(metrics_list[name], metrics_numpy[name])


def test_save_load(tmpdir):
    np.random.seed(42)

    env = GridWorld.from_size(3, 3, (2, 2), goal_reward=10.)
    dataset = generate_dataset(env, 20)

    path = tmpdir / 'dataset_test.msh'
    dataset.save(path)

    new_dataset = dataset.load(path)

    assert vars(dataset).keys() == vars(new_dataset).keys()

    assert np.array_equal(dataset.state, new_dataset.state) and \
           np.array_equal(dataset.action, new_dataset.action) and \
           np.array_equal(dataset.reward, new_dataset.reward) and \
           np.array_equal(dataset.next_state, new_dataset.next_state) and \
           np.array_equal(dataset.absorbing, new_dataset.absorbing) and \
           np.array_equal(dataset.last, new_dataset.last)

    assert dataset._dataset_info.gamma == new_dataset._dataset_info.gamma

    assert len(dataset.info) == len(new_dataset.info)
    for key in dataset.info:
        assert np.array_equal(dataset.info[key], new_dataset.info[key])

    n = 5
    states = np.arange(n * 2).reshape(n, 2).astype(float)
    actions = np.arange(n).reshape(n, 1).astype(float)
    rewards = np.arange(n).astype(float)
    next_states = states + 1
    absorbings = np.zeros(n, dtype=bool)
    lasts = np.array([False, False, True, False, True])
    policy_states = np.arange(n).reshape(n, 1).astype(float)
    policy_next_states = policy_states + 1

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                 policy_state=policy_states, policy_next_state=policy_next_states,
                                 backend='numpy', policy_backend='torch', gamma=0.9)

    path = tmpdir / 'dataset_split.msh'
    dataset.save(path)
    new_dataset = Dataset.load(path)

    assert vars(dataset).keys() == vars(new_dataset).keys()
    assert new_dataset.is_stateful
    assert isinstance(new_dataset.policy_state, torch.Tensor)
    assert np.array_equal(new_dataset.state, states)
    assert torch.equal(new_dataset.policy_state, torch.from_numpy(policy_states))
    assert new_dataset.n_episodes == 2


def test_compute_j_incomplete():
    states = np.arange(12).reshape(6, 2).astype(float)
    actions = np.zeros((6, 1))
    rewards = np.ones(6)
    next_states = states + 1
    absorbings = np.zeros(6, dtype=bool)
    lasts = np.array([False, False, True, False, False, False])

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts, gamma=0.9)

    assert np.array_equal(dataset.compute_J(), np.array([3.0]))
    assert np.array_equal(dataset.compute_J(skip_incomplete=False), np.array([3.0, 3.0]))
    assert np.array_equal(dataset.undiscounted_return, np.array([3.0]))
    assert dataset.n_episodes == 1
    assert dataset.n_absorbing_episodes == 0
    assert np.array_equal(dataset.episodes_length, np.array([3]))
    assert dataset.compute_metrics() == dict(min_J=3.0, max_J=3.0, mean_J=3.0, median_J=3.0, n_episodes=1)

    states = np.arange(6).reshape(3, 2).astype(float)
    actions = np.zeros((3, 1))
    rewards = np.ones(3)
    next_states = states + 1
    absorbings = np.zeros(3, dtype=bool)
    lasts = np.zeros(3, dtype=bool)

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts, gamma=0.9)

    assert len(dataset.compute_J()) == 0
    assert len(dataset.undiscounted_return) == 0
    assert np.array_equal(dataset.compute_J(skip_incomplete=False), np.array([3.0]))
    assert dataset.n_episodes == 0
    assert len(dataset.episodes_length) == 0
    assert dataset.compute_metrics() == dict(n_episodes=0)


def test_from_array_list():
    states = np.arange(12).reshape(6, 2).astype(float)
    actions = np.zeros((6, 1))
    rewards = np.ones(6)
    next_states = states + 1
    absorbings = np.zeros(6)
    lasts = np.array([0, 0, 1, 0, 0, 1])

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                 backend='list', gamma=0.9)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_episodes == 2
    assert len(dataset) == 6
    assert dataset._dataset_info.state_shape == (2,)
    assert dataset._dataset_info.action_shape == (1,)
    assert not dataset.is_stateful
    assert np.array_equal(dataset.compute_J(), np.array([3.0, 3.0]))

    for original, restored in zip((states, actions, rewards, next_states, absorbings, lasts),
                                  dataset.parse(to='numpy')):
        assert np.array_equal(original, restored)

    states = np.arange(8).reshape(4, 2).astype(float)
    actions = np.zeros((4, 1))
    rewards = np.ones(4)
    next_states = states + 1
    absorbings = np.zeros(4)
    lasts = np.array([0, 0, 0, 1])
    policy_states = np.arange(4).reshape(4, 1).astype(float)
    policy_next_states = policy_states + 1

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                 policy_state=policy_states, policy_next_state=policy_next_states,
                                 backend='list', gamma=0.9)

    assert dataset.is_stateful
    assert dataset._dataset_info.policy_state_shape == (1,)
    assert np.array_equal(np.array(dataset.policy_state), policy_states)
    assert np.array_equal(np.array(dataset.policy_next_state), policy_next_states)

    states = [np.array([0.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])]
    actions = [{'a': 0}, {'a': 1}, {'a': 2}]
    rewards = [1.0, 1.0, 1.0]
    absorbings = [False, False, True]
    lasts = [False, False, True]

    dataset = Dataset.from_array(states, actions, rewards, states, absorbings, lasts,
                                 backend='list', gamma=0.9)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_episodes == 1
    assert dataset._dataset_info.state_shape == (1,)
    assert dataset._dataset_info.action_shape == ()
    assert np.array_equal(dataset.state[1], np.array([0.0, 1.0]))
    assert dataset.action[2] == {'a': 2}
    assert np.array_equal(dataset.compute_J(), np.array([3.0]))

    states = np.arange(12).reshape(6, 2).astype(float)
    actions = np.zeros((6, 1))
    rewards = np.ones(6)
    next_states = states + 1
    absorbings = np.zeros(6)
    lasts = np.array([0, 0, 1, 0, 0, 1])

    list_dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                      backend='list', gamma=0.9)
    numpy_dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                       gamma=0.9)

    for from_list, from_numpy in zip(list_dataset.parse(to='torch'), numpy_dataset.parse(to='torch')):
        assert from_list.dtype == from_numpy.dtype
        assert torch.equal(from_list, from_numpy)

    for from_list, from_numpy in zip(list_dataset.parse(to='numpy'), numpy_dataset.parse(to='numpy')):
        assert from_list.dtype == from_numpy.dtype
        assert np.array_equal(from_list, from_numpy)


def test_policy_backend_split():
    n = 4
    states = np.arange(n * 2).reshape(n, 2).astype(float)
    actions = np.arange(n).reshape(n, 1).astype(float)
    rewards = np.arange(n).astype(float)
    next_states = states + 1
    absorbings = np.zeros(n, dtype=bool)
    lasts = np.array([False, False, False, True])
    policy_states = np.arange(n).reshape(n, 1).astype(float)
    policy_next_states = policy_states + 1

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                 policy_state=policy_states, policy_next_state=policy_next_states,
                                 backend='numpy', policy_backend='torch', gamma=0.9)

    assert dataset.is_stateful
    assert isinstance(dataset.state, np.ndarray)
    assert isinstance(dataset.policy_state, torch.Tensor)

    s, a, r, ss, ab, last = dataset.parse()
    assert isinstance(s, np.ndarray)

    ps, pns = dataset.parse_policy_state()
    assert isinstance(ps, torch.Tensor)
    assert torch.equal(ps, torch.from_numpy(policy_states))
    assert torch.equal(pns, torch.from_numpy(policy_next_states))

    ps_np, pns_np = dataset.parse_policy_state(to='numpy')
    assert isinstance(ps_np, np.ndarray)
    assert np.array_equal(ps_np, policy_states)

    batch = dataset.parse(get_policy_state=True)
    assert isinstance(batch.policy_state, np.ndarray)
    assert np.array_equal(batch.policy_state, policy_states)
    assert np.array_equal(batch.next_policy_state, policy_next_states)
    assert dataset.parse().policy_state is None
    with pytest.raises(AssertionError):
        Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts, gamma=0.9).parse(
            get_policy_state=True)

    assert dataset.capacity == n

    appended = dataset.copy()
    appended.reserve(2 * n)
    appended += dataset

    assert len(appended) == 2 * n
    assert torch.equal(appended.policy_state, torch.from_numpy(np.concatenate([policy_states, policy_states])))

    dataset.reserve(16)

    assert dataset.capacity == 16
    assert dataset._agent_data.capacity == 16
    assert torch.equal(dataset.policy_state, torch.from_numpy(policy_states))
    assert torch.equal(dataset.policy_next_state, torch.from_numpy(policy_next_states))


def test_add():
    n = 3
    states = np.arange(n * 2).reshape(n, 2).astype(float)
    actions = np.arange(n).reshape(n, 1).astype(float)
    rewards = np.arange(n).astype(float)
    absorbings = np.zeros(n, dtype=bool)
    lasts = np.zeros(n, dtype=bool)

    a = Dataset.from_array(states, actions, rewards, states, absorbings, lasts, gamma=0.9)
    b = Dataset.from_array(states, actions, rewards, states, absorbings, lasts, gamma=0.9)

    result = a + b

    assert len(result) == 2 * n
    assert np.array_equal(result.last, np.zeros(2 * n, dtype=bool))
    assert np.array_equal(a.last, np.zeros(n, dtype=bool))
    assert np.array_equal(b.last, np.zeros(n, dtype=bool))

    a = build_info_dataset(3, 0.0, capacity=8)
    b = build_info_dataset(2, 10.0, capacity=8)

    reference = a + b

    a += b

    assert len(a) == 5
    assert np.array_equal(a.last, reference.last)
    assert np.array_equal(a.reward, reference.reward)
    assert np.array_equal(a.info['idx'], reference.info['idx'])
    assert np.array_equal(a.episode_info['ep'], reference.episode_info['ep'])
    assert np.array_equal(a.theta, reference.theta)

    a = build_info_dataset(3, 0.0, capacity=8)
    b = build_info_dataset(2, 10.0, capacity=8)

    original = a
    a += b

    assert a is original
    assert len(a) == 5

    a = build_info_dataset(3, 0.0, capacity=3)
    b = build_info_dataset(2, 10.0, capacity=3)

    reference = a + b

    original = a
    a += b

    assert a is not original
    assert len(a) == 5
    assert np.array_equal(a.last, reference.last)
    assert np.array_equal(a.reward, reference.reward)
    assert np.array_equal(a.info['idx'], reference.info['idx'])
    assert np.array_equal(a.episode_info['ep'], reference.episode_info['ep'])

    first, second = build_continued_blocks()
    joined = first + second

    assert np.array_equal(joined.state[:, 0], [0., 1., 2., 3., 10., 11., 12., 13.])
    assert np.array_equal(joined.get_init_states()[:, 0], [0., 3., 10., 12.])
    assert np.array_equal(joined.episode_info['ep'], [0., 3., 10., 12.])
    assert np.array_equal(joined.theta[:, 0], [0., 3., 10., 12.])


def build_continued_blocks():
    info = DataBufferInfo('numpy', 'numpy', None, None, 10, 0.9, (1,), float, (1,), float, None, n_envs=2)
    grid = Dataset(info, n_steps=4)
    lasts = [[False, False], [False, True], [True, False], [True, True]]
    resets = [[True, True], [False, False], [False, True], [True, False]]
    blocks = list()
    for t in range(4):
        if any(resets[t]):
            grid.append_episode_info({'ep': np.array([t, 10. + t])}, np.array(resets[t]))
            grid.append_theta_vectorized(np.array([[t], [10. + t]]), np.array(resets[t]))
        states = np.array([[t], [10. + t]])
        grid.append_vectorized((states, np.zeros((2, 1)), np.zeros(2), states + 0.5, np.zeros(2, dtype=bool),
                                np.array(lasts[t])), {}, np.ones(2, dtype=bool))
        if t % 2 == 1:
            blocks.append(grid.consume().flatten())
            grid.clear(keep_leftovers=True)
    return blocks


def build_info_dataset(n, first_reward, capacity):
    states = np.arange(n * 2).reshape(n, 2).astype(float)
    actions = np.arange(n).reshape(n, 1).astype(float)
    rewards = np.arange(n).astype(float) + first_reward
    next_states = states + 1
    absorbings = np.zeros(n, dtype=bool)
    lasts = np.zeros(n, dtype=bool)
    lasts[-1] = True

    extras = ExtraInfo(1, 'numpy')
    for i in range(n):
        extras.append_step({'idx': float(i + first_reward)})
    extras.append_episode({'ep': float(first_reward)})
    extras.append_theta(np.array([float(first_reward)]))

    dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                 extras=extras, gamma=0.9)
    dataset.reserve(capacity)
    return dataset


def test_capacity():
    a = build_info_dataset(3, 0.0, capacity=4)

    assert a.capacity == 4

    a.reserve(2)
    assert a.capacity == 4

    a.reserve(16)
    assert a.capacity == 16
    assert len(a) == 3
    assert np.array_equal(a.reward, np.array([0.0, 1.0, 2.0]))

    states = np.arange(6).reshape(3, 2).astype(float)
    actions = np.zeros((3, 1))
    rewards = np.ones(3)
    absorbings = np.zeros(3, dtype=bool)
    lasts = np.array([False, False, True])

    dataset = Dataset.from_array(states, actions, rewards, states, absorbings, lasts,
                                 backend='list', gamma=0.9)

    assert dataset.capacity is None
    dataset.reserve(100)
    assert dataset.capacity is None
    assert len(dataset) == 3

    for index in (np.array([0, 2]), slice(0, 4, 2)):
        view = build_info_dataset(4, 0.0, capacity=8).get_view(index, copy=True)
        view += build_info_dataset(2, 10.0, capacity=2)

        assert len(view) == 4 and np.array_equal(view.reward, [0., 2., 10., 11.])

    info = build_info_dataset(3, 0.0, capacity=3)

    assert np.array_equal(info.get_info('idx'), [0., 1., 2.])
    assert info.get_info('idx', 1) == 1.
    empty = info.select_random_samples(0)

    assert isinstance(empty, Dataset) and len(empty) == 0
    with pytest.raises(NotImplementedError):
        info.parse(to='jax')


def test_abstract():
    dataset_info = DataBufferInfo('numpy', 'numpy', None, None, 10, 0.9, (1,), float, (1,), float, None, n_envs=2)

    assert type(Dataset(dataset_info, n_steps=4)) is VectorizedDataset
    assert type(Dataset(dataset_info.flat(), n_steps=4)) is StreamDataset

    calls = [
        lambda: Dataset.__add__(None, None),
        lambda: Dataset.append(None, None, None),
        lambda: Dataset._append_batch(None, None),
        lambda: Dataset.clear(None),
        lambda: Dataset.get_view(None, None),
        lambda: Dataset.flatten(None),
        lambda: Dataset.item(None),
        lambda: Dataset.parse(None),
        lambda: Dataset.parse_policy_state(None),
        lambda: Dataset.select_first_episodes(None, 1),
        lambda: Dataset.select_random_samples(None, 1),
        lambda: Dataset.get_init_states(None),
        lambda: Dataset.compute_J(None),
        lambda: Dataset.last_or_boundary.fget(None),
        lambda: Dataset.episodes_length.fget(None),
        lambda: Dataset.n_episodes.fget(None),
        lambda: Dataset.n_absorbing_episodes.fget(None),
        lambda: Dataset.n_steps.fget(None),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            call()


def test_generate():
    env_info = EnvInfo(Box(-np.ones(1), np.ones(1), (1,)), Box(-np.ones(1), np.ones(1), (1,)), 0.9, 10, n_envs=2)
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='numpy')
    dataset = Dataset.generate(env_info, agent_info, n_steps=4)
    dataset.append((np.array([1.]), np.zeros(1), 1., np.array([1.5]), False, True), {})

    assert type(dataset) is StreamDataset and len(dataset) == dataset.size == dataset.n_steps == 1
    assert np.array_equal(dataset.state, np.array([[1.]])) and np.array_equal(dataset.last, np.array([True]))


def test_to_backend():
    extras = ExtraInfo(1, 'torch')
    extras.append_step({'x': torch.tensor(1.)})
    extras.append_step({'x': torch.tensor(2.)})

    n_steps = 2
    state = torch.zeros(n_steps, 1)
    action = torch.zeros(n_steps, 1)
    reward = torch.zeros(n_steps)
    next_state = torch.zeros(n_steps, 1)
    absorbing = torch.zeros(n_steps, dtype=torch.bool)
    last = torch.zeros(n_steps, dtype=torch.bool)
    last[-1] = True

    dataset = Dataset.from_array(state, action, reward, next_state, absorbing, last, extras=extras, backend='torch')
    converted = dataset.to_backend('numpy')

    assert isinstance(converted.state, np.ndarray)
    assert isinstance(converted.info['x'], np.ndarray)
    assert np.array_equal(converted.info['x'], np.array([1., 2.]))

    dataset = Dataset.from_array(np.zeros((3, 2)), np.zeros((3, 1)), np.ones(3), np.zeros((3, 2)),
                                 np.zeros(3, dtype=bool), np.array([False, False, True]), horizon=50, gamma=0.5)

    converted = dataset.to_backend('torch')

    assert converted._dataset_info.horizon == 50
    assert converted._dataset_info.gamma == 0.5
    assert torch.allclose(converted.discounted_return, torch.tensor([1.75]))

    dataset = make_stream([0, 1, 2], [0, 0, 1]).to_backend('torch')

    assert dataset.to_backend('torch', device='cpu') is dataset
    assert dataset.to_backend('torch') is dataset


def make_stream(states, lasts, continuing=False):
    n = len(states)
    states = np.array(states, dtype=float)[:, None]
    return Dataset.from_array(states, np.zeros((n, 1)), np.zeros(n), states + 0.5, np.zeros(n, dtype=bool),
                              np.array(lasts, dtype=bool), gamma=0.5, continuing=continuing)


def test_walk():
    dataset = make_stream([0, 1, 2, 3, 4, 5], [0, 0, 1, 0, 0, 1])

    back, back_valid = dataset.walk_back(np.array([1, 4, 5]), 3)
    forward, forward_valid = dataset.walk_forward(np.array([0, 3]), 3)

    assert np.array_equal(back, np.array([[1, 0, 0, 0], [4, 3, 3, 3], [5, 4, 3, 3]]))
    assert np.array_equal(back_valid, np.array([[True, True, False, False], [True, True, False, False],
                                                [True, True, True, False]]))
    assert np.array_equal(forward, np.array([[0, 1, 2, 2], [3, 4, 5, 5]]))
    assert np.array_equal(forward_valid, np.array([[True, True, True, False], [True, True, True, False]]))


def make_coded(ends=(False, True)):
    info = DataBufferInfo('numpy', 'numpy', None, None, 10, 0.9, (1,), float, (1,), float, None, n_envs=2)
    grid = Dataset(info, n_steps=2)
    for t in range(2):
        states = np.array([[t], [2. + t]])
        grid.append_vectorized((states, np.zeros((2, 1)), np.zeros(2), states + 0.5, np.zeros(2, dtype=bool),
                                np.array(ends) & (t == 1)), {}, np.ones(2, dtype=bool))
    return grid.flatten()


def test_layout():
    stitched = make_stream([0, 1], [0, 0]) + make_stream([2], [1], continuing=True)
    closed_then_fresh = make_stream([0, 1], [0, 1]) + make_stream([2], [1])

    assert isinstance(make_stream([0, 1, 2], [0, 0, 1])._layout, StreamLayout)
    assert isinstance(stitched._layout, StreamLayout)
    assert isinstance(closed_then_fresh._layout, StreamLayout)
    assert np.array_equal(stitched.last_or_boundary, np.array([False, False, True]))
    assert np.array_equal(closed_then_fresh.last_or_boundary, np.array([False, True, True]))


def test_layout_edges():
    info = DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None, horizon=10,
                          gamma=0.9, state_shape=(1,), state_dtype=np.float64, action_shape=(1,),
                          action_dtype=np.float64, policy_state_shape=None)
    coded = make_coded()

    for empty in (Dataset(info, n_steps=10), coded[0:0]):
        assert len(empty.compute_J(0.5)) == 0
        assert len(empty.episodes_length) == 0
        assert len(empty.get_init_states()) == 0
        assert len(empty.last_or_boundary) == 0
        assert len(empty.to_backend('torch')) == 0

        empty.clear()

        assert len(empty) == 0 and empty._layout.first == EpisodeLayout.Boundary.FRESH

    with pytest.raises(NotImplementedError):
        len(EpisodeLayout('numpy'))
    with pytest.raises(NotImplementedError):
        EpisodeLayout('numpy').size

    strided = coded[::2]

    assert isinstance(coded._layout, CodedLayout)
    assert np.array_equal(coded.episodes_length, [2])
    assert np.array_equal(strided.state[:, 0], [0., 2.])
    assert np.array_equal(strided.last_or_boundary, [True, True])
    assert len(strided.episodes_length) == 0
    assert np.array_equal(make_stream([0, 1, 2, 3], [0, 1, 0, 1])[::2].last_or_boundary, [True, True])

    mixed = make_stream([5], [1]) + coded
    appended = make_stream([5], [1])
    appended.reserve(8)
    appended += coded
    stitched = make_coded((True, False)) + make_stream([4], [1], continuing=True)
    doubled = make_coded()
    doubled.reserve(8)
    doubled += make_coded()

    assert doubled._layout.open_tails.tolist() == (make_coded() + make_coded())._layout.open_tails.tolist() == [5]
    for dataset in (mixed, appended):
        assert isinstance(dataset._layout, CodedLayout)
        assert np.array_equal(dataset.state[:, 0], [5., 0., 1., 2., 3.])
        assert np.array_equal(dataset.last_or_boundary, [True, False, True, False, True])
        assert np.array_equal(dataset.episodes_length, [1, 2])
    assert np.array_equal(stitched.state[:, 0], [0., 1., 2., 3., 4.])
    assert np.array_equal(stitched.last_or_boundary, [False, True, False, False, True])
    assert np.array_equal(stitched.episodes_length, [2, 3])
    with pytest.raises(ValueError):
        coded[0:4] + make_stream([4], [1], continuing=True)

    continuing = make_stream([0, 1, 2, 3, 4], [0, 1, 0, 1, 1], continuing=True)

    assert np.array_equal(continuing.select_first_episodes(2).state[:, 0], [2., 3., 4.])
    assert len(continuing.select_first_episodes(2).get_init_states()) == 2

    coded.reserve(8)
    coded.append((np.array([9.]), np.zeros(1), 0., np.array([9.5]), False, True), {})

    assert np.array_equal(coded.state[:, 0], [0., 1., 2., 3., 9.])
    assert np.array_equal(coded.last_or_boundary, [False, True, False, True, True])


def test_list_layout():
    converted = make_coded().to_backend('list').to_backend('torch')

    assert converted._layout.array().dtype == torch.int8
    assert torch.equal(converted.state[:, 0], torch.tensor([0., 1., 2., 3.]))

    env = StaggeredCountingVecEnv()
    agent = DummyAgent(env.info, ZeroPolicy())
    Core(agent, env).learn(n_steps=27, n_steps_per_fit=9, quiet=True)

    joined = agent.fits[1].to_backend('list') + agent.fits[2].to_backend('list')

    assert [float(state[0]) for state in joined.state] == [100., 101., 102., 203., 200., 201., 202., 203., 200., 303.,
                                                           304., 300., 301., 302., 303., 100., 101., 102.]
    assert [bool(last) for last in joined.last] == [False, False, True, True, False, False, False, True, False, False,
                                                    True, False, False, False, False, False, False, True]
    assert joined._layout.pending_tails(joined._last_array()).tolist() == [8, 14]


@needs_cuda()
def test_history_state_cross_device():
    entries = HistoryState('numpy', None, np.array([0, 3]), {'obs_history': np.array([[1.], [2.]])})

    view = entries.get_view(torch.tensor([3, 1], device='cuda'), 5)
    kept = entries.drop(torch.tensor([0], device='cuda'), 5)

    assert np.array_equal(view.positions, np.array([0]))
    assert np.array_equal(view.windows('obs_history'), np.array([[2.]]))
    assert np.array_equal(kept.positions, np.array([3]))
    assert np.array_equal(kept.windows('obs_history'), np.array([[2.]]))


class CudaCountingVecEnv(VectorizedEnvironment):
    def __init__(self):
        super().__init__(EnvInfo(Box(-1000, 1000, shape=(1,)), Box(-1000, 1000, shape=(1,)), 0.9, 100,
                                 backend='torch', device='cuda', n_envs=3))
        self._s = torch.zeros(3, 1, device='cuda')
        self._t = torch.zeros(3, device='cuda')

    def reset_all(self, env_mask, state=None):
        self._s[env_mask] = 100. * (1 + torch.arange(3, device='cuda')[env_mask, None].float())
        self._t[env_mask] = 0
        return self._s.clone(), {}

    def step_all(self, env_mask, action):
        self._s[env_mask] += 1
        self._t[env_mask] += 1
        return self._s.clone(), torch.ones(3, device='cuda'), (self._t >= 4) & env_mask, {}


class StateTrackingPolicy(StatefulPolicy):
    def __init__(self):
        super().__init__((1,), backend='numpy')

    def reset_vectorized(self, start_mask):
        self._policy_state = np.zeros((len(start_mask), 1))
        return self._policy_state

    def _draw_action(self, state, policy_state, **kwargs):
        return state[:, :1], state[:, :1].copy()


@needs_cuda()
def test_policy_states_cross_device():
    env = CudaCountingVecEnv()
    agent = DummyAgent(env.info, StateTrackingPolicy())
    Core(agent, env).learn(n_steps=30, n_steps_per_fit=7, quiet=True)

    view = agent.fits[1][torch.tensor([3, 0], device='cuda')]
    joined = agent.fits[1] + agent.fits[2]

    assert np.array_equal(view.policy_next_state[:, 0], np.array([203., 103.]))
    assert torch.equal(joined.state[:, 0].cpu(), torch.tensor([103., 100., 101., 102., 202., 203., 200., 201., 202.,
                                                               302., 303., 300., 301., 302.]))
    assert np.array_equal(joined.policy_next_state[:, 0], joined.state[:, 0].cpu().numpy())


def test_history_state():
    entries = HistoryState('torch', None, torch.tensor([0, 3]), {'obs_history': torch.tensor([[1.], [2.]])})

    torch_view = entries.get_view(torch.tensor([2, 3, 1]), 5)
    numpy_view = entries.get_view(np.array([2, 3, 1]), 5)

    for view in (torch_view, numpy_view):
        assert torch.equal(view.positions, torch.tensor([1]))
        assert torch.equal(view.windows('obs_history'), torch.tensor([[2.]]))

    appended = HistoryState('torch').concatenate(entries, 4, True)

    assert torch.equal(appended.positions, torch.tensor([7]))
    assert torch.equal(appended.windows('obs_history'), torch.tensor([[2.]]))


def test_integer_index():
    info = DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None, horizon=10,
                          gamma=0.9, state_shape=(1,), state_dtype=np.float64, action_shape=(1,),
                          action_dtype=np.float64, policy_state_shape=None)
    dataset = Dataset(info, n_steps=10)
    for value in (1., 2., 3.):
        dataset.append((np.array([value]), np.zeros(1), value, np.array([value]), False, value == 3.), {})

    assert dataset[-1][0][0] == 3.
    assert dataset[-3][0][0] == 1.
    with pytest.raises(IndexError):
        dataset[3]
    with pytest.raises(IndexError):
        dataset[-4]


class StaggeredCountingVecEnv(VectorizedEnvironment):
    def __init__(self):
        super().__init__(EnvInfo(Box(-1000, 1000, shape=(1,)), Box(-1000, 1000, shape=(1,)), 0.9, 100, n_envs=3))
        self._s = np.zeros((3, 1))
        self._t = np.zeros(3)

    def reset_all(self, env_mask, state=None):
        self._s[env_mask] = 100. * (1 + np.arange(3)[env_mask, None])
        self._t[env_mask] = 0
        return self._s.copy(), {}

    def step_all(self, env_mask, action):
        self._s[env_mask] += 1
        self._t[env_mask] += 1
        return self._s.copy(), np.ones(3), (self._t >= 3 + np.arange(3)) & env_mask, {}
