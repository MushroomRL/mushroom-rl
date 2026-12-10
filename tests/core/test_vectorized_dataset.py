import numpy as np
import pytest
import torch

from helper.arrays import to_numpy
from helper.cases import backend_devices
from helper.dummies import DummyAgent, ZeroPolicy

from mushroom_rl.core import Core, MDPInfo, StreamDataset, VectorizedEnvironment
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.spaces import Box
from mushroom_rl.core.vectorized_dataset import VectorizedDataset


def make_info():
    return DataBufferInfo(env_backend='numpy', agent_backend='torch', env_device=None, agent_device=None,
                          horizon=10, gamma=0.9, state_shape=(2,), state_dtype=np.float64,
                          action_shape=(1,), action_dtype=np.float64, policy_state_shape=(1,), n_envs=2)


class StaggeredVecEnv(VectorizedEnvironment):
    def __init__(self, backend, device):
        mdp_info = MDPInfo(Box(-100., 100., shape=(2,)), Box(-1., 1., shape=(1,)), .9, 6, backend=backend,
                           device=device, n_envs=3)
        self._lengths = np.array([3, 4, 7])
        self._t = np.zeros(3, dtype=int)
        super().__init__(mdp_info)

    def reset_all(self, env_mask, state=None):
        self._t[self._mask(env_mask)] = 0
        return self._state(), {}

    def step_all(self, env_mask, action):
        env_mask = self._mask(env_mask)
        self._t[env_mask] += 1
        reward = 10. * np.arange(3) + self._t
        absorbing = (self._t >= self._lengths) & env_mask
        return self._state(), self._convert(reward), self._convert(absorbing), {}

    def _mask(self, env_mask):
        return to_numpy(env_mask).astype(bool)

    def _state(self):
        return self._convert(np.stack([np.arange(3), self._t], axis=1).astype(float))

    def _convert(self, array):
        if self.info.backend_name == 'torch':
            return torch.as_tensor(array, device=self.info.device)
        return array


def append_steps(dataset, n_steps, n_envs=2):
    mask = np.ones(n_envs, dtype=bool)
    for t in range(n_steps):
        state = np.full((n_envs, 2), float(t))
        action = np.full((n_envs, 1), float(t))
        reward = np.ones(n_envs)
        next_state = state + 1
        absorbing = np.zeros(n_envs, dtype=bool)
        last = np.zeros(n_envs, dtype=bool)
        policy_state = torch.full((n_envs, 1), float(t))
        policy_next_state = policy_state + 1
        step = (state, action, reward, next_state, absorbing, last, policy_state, policy_next_state)
        dataset.append_vectorized(step, {}, mask)


def test_flatten():
    dataset = VectorizedDataset(make_info(), n_steps=10)
    append_steps(dataset, 3)

    assert isinstance(dataset.mask, np.ndarray)
    assert dataset.mask.shape == (3, 2)

    assert dataset.n_steps == 6

    view = dataset.get_view(slice(0, 2))

    with pytest.raises(AssertionError, match='consumed'):
        view.consume(3)
    assert view.n_steps == 4
    assert dataset.get_view(slice(0, 2)).n_steps == 4
    assert dataset.n_steps == 6

    shared = VectorizedDataset(make_info(), n_steps=10)
    append_steps(shared, 3)
    sliced = shared.get_view(slice(0, 2))
    extended = shared.get_view(slice(0, 2), copy=True)

    assert sliced.n_steps == 4
    shared.consume(3)
    append_steps(extended, 1)

    assert sliced.n_steps == int(sliced.mask.sum()) == 1 and sliced.size == 4
    assert extended.n_steps == int(extended.mask.sum()) == 6 and len(extended) == 3

    hand_built = VectorizedDataset(make_info(), n_steps=10)
    append_steps(hand_built, 3)

    assert np.array_equal(hand_built.compute_J(skip_incomplete=False), np.array([3., 3.]))
    assert len(hand_built[0:2].flatten().get_init_states()) == len(hand_built.flatten().get_init_states()) == 2

    flat = dataset.flatten()

    assert len(flat) == 6
    assert flat.n_steps == 6
    assert isinstance(flat.state, np.ndarray)
    assert isinstance(flat.policy_state, torch.Tensor)
    assert flat.policy_state.shape == (6, 1)
    assert flat.is_stateful

    info = DataBufferInfo(env_backend='list', agent_backend='list', env_device=None, agent_device=None, horizon=10,
                          gamma=0.9, state_shape=(2,), state_dtype=np.float64, action_shape=(1,),
                          action_dtype=np.float64, policy_state_shape=None, n_envs=2)

    assert VectorizedDataset(info, n_steps=10).capacity is None


def make_episodes():
    dataset = VectorizedDataset(make_info(), n_steps=10)
    mask = np.array([True, True])
    for t in range(5):
        state = np.full((2, 2), float(t))
        last = np.full(2, t in (1, 4))
        step = (state, np.zeros((2, 1)), np.full(2, t + 1.), state + 1, np.zeros(2, dtype=bool), last,
                torch.zeros(2, 1), torch.zeros(2, 1))
        dataset.append_vectorized(step, {}, mask)
    return dataset.consume()


def test_array_view():
    consumed = make_episodes()
    view = consumed[np.array([0, 3])]
    flat_view = consumed.flatten()[np.array([0, 3])]

    assert np.array_equal(view.compute_J(skip_incomplete=False), np.array([1., 4., 1., 4.]))
    assert np.array_equal(flat_view.compute_J(skip_incomplete=False), np.array([1., 4.]))
    assert len(view.get_init_states()) == 2 and len(flat_view.get_init_states()) == 1
    assert len(view.flatten()._layout.pending_heads()) == 0
    assert np.array_equal(consumed[::3].compute_J(skip_incomplete=False), view.compute_J(skip_incomplete=False))

    converted = consumed.to_backend('torch', 'cpu')[np.array([0, 3])]

    assert np.array_equal(to_numpy(converted.compute_J(skip_incomplete=False)), np.array([1., 4., 1., 4.]))
    assert len(consumed[np.array([2, 0])].get_init_states()) == 4

    holes = VectorizedDataset(make_info(), n_steps=10)
    for t, (mask, last) in enumerate(zip([[True, True], [False, True], [True, True]], [False, False, True])):
        state = np.full((2, 2), float(t))
        step = (state, np.zeros((2, 1)), np.full(2, 2. ** t), state + 1, np.zeros(2, dtype=bool),
                np.array([last, False]), torch.zeros(2, 1), torch.zeros(2, 1))
        holes.append_vectorized(step, {}, np.array(mask))
    hole_view = holes[np.array([0, 2])]

    assert np.array_equal(hole_view.compute_J(0.5, skip_incomplete=False), [3., 1., 4.])
    assert np.array_equal(hole_view.episodes_length, [2])


def test_grid_methods():
    consumed = make_episodes()
    first_two = consumed.select_first_episodes(2)
    first_three = consumed.select_first_episodes(3)
    back = consumed.walk_back(np.array([8]), 3)
    forward = consumed.walk_forward(np.array([0]), 2)
    edge = consumed.walk_forward(np.array([8]), 3)
    samples = consumed.select_random_samples(7)

    assert first_two.n_steps == 5 and np.array_equal(first_two.compute_J(), np.array([3., 12.]))
    assert first_three.n_steps == 7 and np.array_equal(first_three.compute_J(), np.array([3., 12., 3.]))
    assert np.array_equal(first_three.compute_J(), consumed.flatten().select_first_episodes(3).compute_J())
    assert np.array_equal(back[0], np.array([[8, 6, 4, 4]])) and np.array_equal(back[1], [[True, True, True, False]])
    assert np.array_equal(forward[0], np.array([[0, 2, 2]])) and np.array_equal(forward[1], [[True, True, False]])
    assert np.array_equal(edge[0], np.array([[8, 8, 8, 8]])) and np.array_equal(edge[1], [[True, False, False, False]])
    assert type(samples) is StreamDataset and len(samples) == 7
    with pytest.raises(IndexError):
        consumed.select_first_episodes(5)

    continued = VectorizedDataset(make_info(), n_steps=10)
    lasts = [[False, False], [False, False], [True, False], [False, True], [True, True], [True, True]]
    for t, last in enumerate(lasts):
        state = np.array([[t, t], [10. + t, 10. + t]])
        step = (state, np.zeros((2, 1)), np.ones(2), state + 1, np.zeros(2, dtype=bool), np.array(last),
                torch.zeros(2, 1), torch.zeros(2, 1))
        continued.append_vectorized(step, {}, np.array([True, True]))
        if t == 1:
            continued.consume()
            continued.clear(keep_leftovers=True)
    selected = continued.select_first_episodes(3)
    flat_selected = continued.flatten().select_first_episodes(3)

    assert np.array_equal(selected.flatten().state[:, 0], [3., 4., 5., 14.])
    assert np.array_equal(flat_selected.state[:, 0], [3., 4., 5., 14.])
    assert len(selected.flatten().get_init_states()) == len(flat_selected.get_init_states()) == 3
    with pytest.raises(IndexError):
        continued.select_first_episodes(5)

    episodic = VectorizedDataset(make_info(), n_steps=10)
    starts = np.array([True, True])
    for t, last in enumerate([[False, False], [True, False], [False, True], [True, False], [False, True]]):
        if starts.any():
            episodic.append_theta_vectorized(torch.tensor([[t], [10. + t]]), starts)
            episodic.append_episode_info({'ep': np.array([t, 10. + t])}, starts)
        state = np.array([[t, t], [10. + t, 10. + t]])
        step = (state, np.zeros((2, 1)), np.ones(2), state + 1, np.zeros(2, dtype=bool), np.array(last),
                torch.zeros(2, 1), torch.zeros(2, 1))
        episodic.append_vectorized(step, {}, np.array([True, True]))
        starts = np.array(last)
    returns = episodic.compute_J()
    selected = episodic.select_first_episodes(3)

    assert np.array_equal(selected.theta[:, 0], [0., 2., 10.])
    assert np.array_equal(selected.episode_info['ep'], [0., 2., 10.])
    assert np.array_equal(selected.flatten().get_init_states()[:, 0], [0., 2., 10.])

    selected.clear()

    assert episodic.n_steps == 10 and np.array_equal(episodic.compute_J(), returns)
    assert np.array_equal(episodic.theta[:, 0], [0., 2., 4., 10., 13.])


def test_clear_leftovers():
    dataset = VectorizedDataset(make_info(), n_steps=10)
    append_steps(dataset, 3)

    consumed = dataset.consume(5)

    assert consumed.n_steps == 5
    assert dataset.n_steps == 1

    consumed.flatten()
    consumed.clear()
    n_carry = dataset.clear(keep_leftovers=True)

    assert int(n_carry) == 1
    assert dataset.n_steps == 1
    assert len(dataset) == 1
    assert dataset._agent_data is not None
    assert dataset.mask.sum() == 1
    assert np.array_equal(dataset.mask, np.array([[False, True]]))
    assert np.array_equal(dataset.state[0], np.full((2, 2), 2.0))

    assert dataset.clear() == 0
    assert len(dataset) == 0
    assert dataset.n_steps == 0
    assert dataset.n_absorbing_episodes == 0

    append_steps(dataset, 3)
    consumed = dataset.consume(3)

    assert np.shares_memory(consumed.state, dataset.state)
    assert int(dataset.clear(keep_leftovers=True)) == 3
    assert len(dataset) == 2
    assert dataset.n_steps == 3
    assert np.array_equal(dataset.mask, np.array([[False, True], [True, True]]))
    assert np.array_equal(dataset.state[:, 0, 0], np.array([1.0, 2.0]))

    dataset.clear()
    append_steps(dataset, 4)
    dataset.consume(2)
    dataset.clear(keep_leftovers=True)
    dataset.consume(2)

    assert int(dataset.clear(keep_leftovers=True)) == 4
    assert len(dataset) == 2
    assert dataset.mask.sum() == 4
    assert np.array_equal(dataset.state[:, 0, 0], np.array([2.0, 3.0]))

    dataset.clear()
    append_steps(dataset, 2)
    dataset += make_episodes()[np.array([0, 2])]
    dataset.consume(6)
    dataset.clear(keep_leftovers=True)

    assert np.array_equal(dataset.parse().state[:, 0], np.array([2.0, 2.0]))

    coded = VectorizedDataset(make_info(), n_steps=20)
    append_steps(coded, 1)
    coded += make_episodes()[np.array([0, 2])]
    append_steps(coded, 1)
    coded.consume(7).clear()

    assert coded._layout.stores_boundary_codes and int(coded.clear(keep_leftovers=True)) == 1

    split = VectorizedDataset(make_info(), n_steps=10)
    starts = np.array([True, True])
    for t, last in enumerate([[False, True], [False, False], [True, False], [False, False]]):
        if starts.any():
            split.append_episode_info({'ep': np.array([t, 10. + t])}, starts)
            split.append_theta_vectorized(torch.tensor([[t], [10. + t]]), starts)
        state = np.array([[t, t], [10. + t, 10. + t]])
        step = (state, np.zeros((2, 1)), np.ones(2), state + 1, np.zeros(2, dtype=bool), np.array(last),
                torch.zeros(2, 1), torch.zeros(2, 1))
        split.append_vectorized(step, {}, np.array([True, True]))
        starts = np.array(last)
        if t == 1:
            first = split.consume(3).flatten()
            split.clear(keep_leftovers=True)
    second = split.consume(3)

    assert np.array_equal(second.theta[:, 0], [11.])

    second = second.flatten()
    split.clear(keep_leftovers=True)
    third = split.consume().flatten()
    joined = first + second + third

    assert np.array_equal(first.episode_info['ep'], [0., 10.]) and np.array_equal(first.theta[:, 0], [0., 10.])
    assert np.array_equal(second.episode_info['ep'], [11.]) and np.array_equal(third.theta[:, 0], [3.])
    assert np.array_equal(joined.episode_info['ep'], joined.get_init_states()[:, 0])


@pytest.mark.parametrize('episode_ends, lasts',
                         [(set(), [False] * 9), ({(1, 0), (0, 2)}, [False, True] + [False] * 4 + [True, False, False])])
def test_flatten_lasts(episode_ends, lasts):
    info = DataBufferInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                          horizon=10, gamma=0.9, state_shape=(1,), state_dtype=np.float64,
                          action_shape=(1,), action_dtype=np.float64, policy_state_shape=None, n_envs=3)
    dataset = VectorizedDataset(info, n_steps=12)

    active_steps = [4, 2, 3]
    for t in range(4):
        mask = np.array([t < steps for steps in active_steps])
        last = np.array([(t, e) in episode_ends for e in range(3)])
        step = (np.full((3, 1), float(t)), np.zeros((3, 1)), np.arange(3) + 10. * t,
                np.full((3, 1), t + 1.), np.zeros(3, dtype=bool), last)
        dataset.append_vectorized(step, {}, mask)

    flat = dataset.flatten()

    assert np.array_equal(np.asarray(flat.reward), np.array([0., 10., 20., 30., 1., 11., 2., 12., 22.]))
    assert np.array_equal(np.asarray(flat.last).astype(bool), np.array(lasts))


def make_infinite_horizon_info():
    return DataBufferInfo(env_backend='list', agent_backend='numpy', env_device=None, agent_device=None,
                          horizon=np.inf, gamma=0.9, state_shape=(1,), state_dtype=np.float64,
                          action_shape=(1,), action_dtype=np.float64, policy_state_shape=(1,), n_envs=2)


def append_stateful_steps(dataset, n_steps):
    mask = np.array([True, True])
    for t in range(n_steps):
        values = 10. * np.arange(2)[:, None] + t
        step = (values, np.zeros((2, 1)), np.ones(2), values + 1, np.zeros(2, dtype=bool), np.zeros(2, dtype=bool),
                values, values + 0.5)
        dataset.append_vectorized(step, {}, mask)


def test_flatten_policy_state():
    dataset = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(dataset, 3)

    flat = dataset.flatten()
    policy_state, policy_next_state = flat.parse_policy_state()

    assert np.array_equal(np.asarray(flat.state)[:, 0], np.array([0., 1., 2., 10., 11., 12.]))
    assert np.array_equal(policy_state[:, 0], np.array([0., 1., 2., 10., 11., 12.]))
    assert np.array_equal(policy_next_state[:, 0], np.array([0.5, 1.5, 2.5, 10.5, 11.5, 12.5]))


def test_join_empty():
    dataset = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(dataset, 3)
    flat = dataset.flatten()
    empty = VectorizedDataset(make_infinite_horizon_info(), n_steps=10).flatten()

    accumulated = empty
    accumulated += flat
    extended = flat.copy()
    extended += empty

    for joined in (flat + empty, empty + flat, accumulated, extended):
        assert np.array_equal(np.asarray(joined.state), np.asarray(flat.state))
        assert np.array_equal(joined.parse_policy_state()[0], flat.parse_policy_state()[0])
        assert np.array_equal(joined.parse().last, flat.parse().last)


def test_join():
    first = VectorizedDataset(make_info(), n_steps=10)
    second = VectorizedDataset(make_info(), n_steps=10)
    append_steps(first, 2)
    append_steps(second, 2)
    unconsumed = first + second
    appended = first.copy()
    appended += second
    consumed = first.consume()

    assert len(unconsumed) == len(appended) == 4 and unconsumed.n_steps == appended.n_steps == 8
    assert len(unconsumed.get_init_states()) == len(appended.flatten().get_init_states()) == 2
    assert consumed.copy().n_steps == 4
    with pytest.raises(AssertionError, match='consumed'):
        consumed.copy().consume()
    assert VectorizedDataset(make_info(), n_steps=10).consume().n_steps == 0
    assert_grid_parse(VectorizedDataset(make_info(), n_steps=10).consume())

    list_first = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    list_second = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(list_first, 2)
    append_stateful_steps(list_second, 2)

    assert len((list_first + list_second).get_init_states()) == 2

    drained = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(drained, 2)
    drained.consume()

    assert len(drained.compute_J()) == 0 and len(drained.get_init_states()) == 0 and len(drained.flatten()) == 0

    list_grid = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(list_grid, 3)
    list_head = list_grid.consume(2)

    assert [float(state[0]) for state in list_head.flatten().state] == [0., 10.] and list_grid.n_steps == 4

    rest = VectorizedDataset(make_info(), n_steps=10)
    append_steps(rest, 3)
    head = rest.consume(2)
    rejoined = head + rest

    assert np.array_equal(rejoined.flatten().state[:, 0], [0., 1., 2., 0., 1., 2.])
    assert np.array_equal(rejoined.flatten().last_or_boundary, [False, False, True, False, False, True])
    assert len(rejoined.get_init_states()) == 2

    extended = consumed.copy()
    extended += VectorizedDataset(make_info(), n_steps=10)
    filled = VectorizedDataset(make_info(), n_steps=10)
    filled += consumed
    empty = VectorizedDataset(make_info(), n_steps=10)
    joined = consumed + second.consume()

    assert len(extended) == 2
    assert len(filled) == 2 and np.array_equal(filled.state, consumed.state)
    assert len(consumed + empty) == 2 and len(empty + consumed) == 2
    assert len(joined) == 4 and len(joined.flatten()) == 8 and len(joined.get_init_states()) == 2

    third = VectorizedDataset(make_info(), n_steps=10)
    append_steps(third, 2)
    sliced = consumed.get_view(slice(None), copy=True)
    sliced += third.consume()

    assert sliced.n_steps == int(sliced.mask.sum()) == 8

    narrow = VectorizedDataset(make_info(), n_episodes=1)
    with pytest.raises(AssertionError, match='does not store'):
        append_steps(narrow, 1)
    append_steps(narrow, 2, n_envs=1)
    narrow = narrow.consume()
    target = consumed.copy()

    with pytest.raises(AssertionError, match='flatten'):
        consumed + narrow
    with pytest.raises(AssertionError, match='flatten'):
        narrow + consumed
    with pytest.raises(AssertionError, match='flatten'):
        target += narrow

    assert len(target) == 2 and target.n_steps == 4 and np.array_equal(target.state, consumed.state)
    assert len(consumed.flatten() + narrow.flatten()) == 6

    with pytest.raises(RuntimeError):
        consumed.append(None, None)


def test_joined_grid():
    joined = VectorizedDataset(make_info(), n_steps=20)
    second = VectorizedDataset(make_info(), n_steps=10)
    append_steps(joined, 2)
    append_steps(second, 2)
    joined += second
    append_steps(joined, 1)

    assert not joined._layout.stores_boundary_codes and len(joined) == 5 and joined.n_steps == 10
    assert len(joined.flatten().get_init_states()) == 2
    assert np.array_equal(joined.walk_back(np.array([7]), 3)[0], [[7, 5, 3, 1]])

    coded = joined.get_view(np.array([0, 2, 3]), copy=True)
    back = coded.walk_back(np.array([5]), 3)
    forward = coded.walk_forward(np.array([1]), 3)

    assert coded._layout.stores_boundary_codes and len(coded.flatten().get_init_states()) == 2
    assert np.array_equal(back[0], [[5, 3, 3, 3]]) and np.array_equal(back[1], [[True, True, False, False]])
    assert np.array_equal(forward[0], [[1, 1, 1, 1]]) and np.array_equal(forward[1], [[True, False, False, False]])
    assert_grid_parse(joined)
    assert_grid_parse(coded)
    assert len(coded[1:3].get_init_states()) == 2 and len(coded[np.array([2])].get_init_states()) == 2
    assert len(VectorizedDataset(make_info(), n_steps=10)[np.array([], dtype=int)]) == 0
    assert_converted(coded, 'torch', 'cpu')

    coded.reserve(20)
    coded += second
    append_steps(coded, 1)
    mixed = second + coded

    assert len(coded) == 6 and coded._layout.stores_boundary_codes and len(coded.flatten().get_init_states()) == 2
    assert len(mixed) == 8 and mixed._layout.stores_boundary_codes and len(mixed.flatten().get_init_states()) == 2
    with pytest.raises(AssertionError, match='consumed'):
        coded.consume(2)
    with pytest.raises(AssertionError, match='leftovers'):
        coded.clear(keep_leftovers=True)

    coded.clear()
    assert_converted(coded, 'torch', 'cpu')

    piece = joined.consume(4)
    append_steps(piece, 1)
    piece += second

    assert len(joined) == 5 and joined.n_steps == 6 and len(piece) == 5 and piece.n_steps == 10

    list_joined = VectorizedDataset(make_infinite_horizon_info(), n_steps=20)
    append_stateful_steps(list_joined, 3)
    list_coded = list_joined.get_view(np.array([0, 2]), copy=True)
    append_stateful_steps(list_coded, 1)

    assert list_coded._layout.stores_boundary_codes and len(list_coded.flatten().get_init_states()) == 2
    assert_grid_parse(list_coded)


def test_load_and_append(tmpdir):
    dataset = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(dataset, 3)
    path = tmpdir / 'list_dataset.msh'

    dataset.save(path)
    loaded = VectorizedDataset.load(path)
    append_stateful_steps(loaded, 1)
    flat = loaded.flatten()

    assert loaded._data.n_envs == 2
    assert np.array_equal(np.asarray(flat.state)[:, 0], np.array([0., 1., 2., 0., 10., 11., 12., 10.]))
    assert np.array_equal(flat.parse_policy_state()[0][:, 0], np.array([0., 1., 2., 0., 10., 11., 12., 10.]))
    assert loaded.consume().n_steps == 8


@pytest.mark.parametrize('backend, device', backend_devices())
@pytest.mark.parametrize('budget, n_fits', [(dict(n_steps=40, n_steps_per_fit=7), 5),
                                            (dict(n_episodes=9, n_episodes_per_fit=2), 4)])
def test_statistics(backend, device, budget, n_fits):
    env = StaggeredVecEnv(backend, device)
    grids = list()

    def compare(grid):
        flat = grid.flatten()
        grids.append(grid)

        assert grid.n_steps == flat.n_steps == int(to_numpy(grid.mask).sum())
        assert to_numpy(grid.n_episodes) == to_numpy(flat.n_episodes)
        assert to_numpy(grid.n_absorbing_episodes) == to_numpy(flat.n_absorbing_episodes)
        for name in ('episodes_length', 'undiscounted_return', 'discounted_return', 'get_init_states'):
            grid_value, flat_value = getattr(grid, name), getattr(flat, name)
            grid_value, flat_value = (grid_value(), flat_value()) if callable(grid_value) else (grid_value, flat_value)
            assert type(grid_value) is type(flat_value)
            assert np.array_equal(to_numpy(grid_value), to_numpy(flat_value))
        assert np.array_equal(to_numpy(grid.compute_J(.5, skip_incomplete=False)),
                              to_numpy(flat.compute_J(.5, skip_incomplete=False)))
        assert {k: to_numpy(v).tolist() for k, v in grid.compute_metrics().items()} == \
            {k: to_numpy(v).tolist() for k, v in flat.compute_metrics().items()}
        assert_grid_parse(grid)

    core = Core(DummyAgent(env.info, ZeroPolicy()), env, callbacks_fit=[compare])
    core.learn(quiet=True, **budget)
    view = core.evaluate(n_steps=24, quiet=True)[1:4]

    assert len(grids) == n_fits
    assert np.array_equal(to_numpy(view.compute_J(skip_incomplete=False)), np.array([5., 1., 39., 69.]))
    assert len(view.get_init_states()) == 4
    with pytest.raises(NotImplementedError):
        grids[-1].item()


def assert_grid_parse(grid):
    mask = to_numpy(grid.mask).astype(bool)
    rows, envs = np.nonzero(mask)
    order = np.argsort(envs * len(mask) + rows, kind='stable')
    batch = grid.parse(get_policy_state=grid.is_stateful)
    expected = grid.flatten().parse(get_policy_state=grid.is_stateful)

    for name in ('state', 'action', 'reward', 'next_state', 'absorbing', 'last', 'policy_state', 'next_policy_state'):
        value, expected_value = getattr(batch, name), getattr(expected, name)
        assert type(value) is type(expected_value)
        if expected_value is not None:
            assert np.array_equal(to_numpy(value)[order], to_numpy(expected_value))
    assert np.array_equal(to_numpy(batch.mask).astype(bool), mask)
    assert np.array_equal(to_numpy(grid.last_or_boundary)[mask], to_numpy(batch.last))
    if grid.is_stateful:
        policy_state = to_numpy(grid.parse_policy_state()[0])
        assert np.array_equal(policy_state[order], to_numpy(expected.policy_state))


def assert_converted(grid, backend, device):
    converted = grid.to_backend(backend, device)
    flat, expected = converted.flatten(), grid.flatten().to_backend(backend, device)

    assert converted.to_backend(backend, device) is converted
    assert converted.n_steps == grid.n_steps and len(converted) == len(grid)
    assert np.array_equal(to_numpy(converted.mask), to_numpy(grid.mask))
    for name in ('state', 'action', 'reward', 'next_state', 'absorbing', 'last', 'episodes_length', 'get_init_states',
                 'compute_J') + (('policy_state', 'policy_next_state') if grid.is_stateful else ()):
        value, expected_value = getattr(flat, name), getattr(expected, name)
        value, expected_value = (value(), expected_value()) if callable(value) else (value, expected_value)
        assert type(value) is type(expected_value)
        assert to_numpy(value).dtype == to_numpy(expected_value).dtype
        assert np.array_equal(to_numpy(value), to_numpy(expected_value))
        if backend == 'torch':
            assert value.device.type == device


@pytest.mark.parametrize('backend, device', backend_devices())
def test_to_backend(backend, device, tmpdir):
    env = StaggeredVecEnv(backend, device)
    targets = [case.values for case in backend_devices() if case.values != (backend, device)
               and not (case.values[1] == 'cuda' and not torch.cuda.is_available())]
    grids = list()

    def convert(grid):
        grids.append(grid)
        for target in targets:
            assert_converted(grid, *target)

    Core(DummyAgent(env.info, ZeroPolicy()), env, callbacks_fit=[convert]).learn(quiet=True, n_steps=40,
                                                                                 n_steps_per_fit=7)

    assert len(grids) == 5

    dataset = VectorizedDataset(make_info(), n_steps=10)
    append_steps(dataset, 3)
    stateful = dataset.consume(5)
    assert_converted(stateful, 'torch', 'cpu')

    with pytest.raises(NotImplementedError):
        stateful.to_backend('list')

    list_grid = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(list_grid, 3)
    assert_converted(list_grid.consume(), 'torch', 'cpu')

    source = VectorizedDataset(make_info(), n_steps=10)
    append_steps(source, 3)
    converted = source.to_backend('torch', 'cpu')
    converted.save(tmpdir / 'converted.msh')
    loaded = VectorizedDataset.load(tmpdir / 'converted.msh')

    assert isinstance(loaded._layout.head, torch.Tensor)
    assert len(converted.flatten()) == len(loaded.flatten()) == 6
    with pytest.raises(AssertionError, match='consumed'):
        converted.consume()
    assert source.n_steps == int(source.mask.sum()) == 6
    assert np.array_equal(source._layout.head, VectorizedDataset(make_info(), n_steps=10)._layout.head)
