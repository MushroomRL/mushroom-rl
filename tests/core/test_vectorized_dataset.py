import numpy as np
import pytest
import torch

from helper.arrays import to_numpy
from helper.cases import backend_devices
from helper.dummies import DummyAgent, ZeroPolicy

from mushroom_rl.core import Core, MDPInfo, VectorizedEnvironment
from mushroom_rl.core.dataset_info import DatasetInfo
from mushroom_rl.core.spaces import Box
from mushroom_rl.core.vectorized_dataset import VectorizedDataset


def make_info():
    return DatasetInfo(env_backend='numpy', agent_backend='torch', env_device=None, agent_device=None,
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
        return self._state(), [{}] * 3

    def step_all(self, env_mask, action):
        env_mask = self._mask(env_mask)
        self._t[env_mask] += 1
        reward = 10. * np.arange(3) + self._t
        absorbing = (self._t >= self._lengths) & env_mask
        return self._state(), self._convert(reward), self._convert(absorbing), [{}] * 3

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
        dataset.append_vectorized(step, [{}] * n_envs, mask)


def test_flatten():
    dataset = VectorizedDataset(make_info(), n_steps=10)
    append_steps(dataset, 3)

    assert isinstance(dataset.mask, np.ndarray)
    assert dataset.mask.shape == (3, 2)

    assert dataset.n_steps == 6

    view = dataset.get_view(slice(0, 2))

    assert view.consume(3).n_steps == 3
    assert view.n_steps == 1
    assert dataset.get_view(slice(0, 2)).n_steps == 4
    assert dataset.n_steps == 6

    shared = VectorizedDataset(make_info(), n_steps=10)
    append_steps(shared, 3)
    sliced = shared.get_view(slice(0, 2))
    extended = shared.get_view(slice(0, 2), copy=True)

    assert sliced.n_steps == 4
    shared.consume(3)
    append_steps(extended, 1)

    assert sliced.n_steps == int(sliced.mask.sum()) == 1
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

    info = DatasetInfo(env_backend='list', agent_backend='list', env_device=None, agent_device=None, horizon=10,
                       gamma=0.9, state_shape=(2,), state_dtype=np.float64, action_shape=(1,),
                       action_dtype=np.float64, policy_state_shape=None, n_envs=2)

    assert VectorizedDataset(info, n_steps=10).capacity is None


def test_clear_leftovers():
    dataset = VectorizedDataset(make_info(), n_steps=10)
    append_steps(dataset, 3)

    consumed = dataset.consume(5)

    assert consumed.n_steps == 5
    assert dataset.n_steps == 1

    consumed.flatten()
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

    append_steps(dataset, 3)
    dataset.consume(3)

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


@pytest.mark.parametrize('episode_ends, lasts',
                         [(set(), [False] * 9), ({(1, 0), (0, 2)}, [False, True] + [False] * 4 + [True, False, False])])
def test_flatten_lasts(episode_ends, lasts):
    info = DatasetInfo(env_backend='numpy', agent_backend='numpy', env_device=None, agent_device=None,
                       horizon=10, gamma=0.9, state_shape=(1,), state_dtype=np.float64,
                       action_shape=(1,), action_dtype=np.float64, policy_state_shape=None, n_envs=3)
    dataset = VectorizedDataset(info, n_steps=12)

    active_steps = [4, 2, 3]
    for t in range(4):
        mask = np.array([t < steps for steps in active_steps])
        last = np.array([(t, e) in episode_ends for e in range(3)])
        step = (np.full((3, 1), float(t)), np.zeros((3, 1)), np.arange(3) + 10. * t,
                np.full((3, 1), t + 1.), np.zeros(3, dtype=bool), last)
        dataset.append_vectorized(step, [{}] * 3, mask)

    flat = dataset.flatten()

    assert np.array_equal(np.asarray(flat.reward), np.array([0., 10., 20., 30., 1., 11., 2., 12., 22.]))
    assert np.array_equal(np.asarray(flat.last).astype(bool), np.array(lasts))


def make_infinite_horizon_info():
    return DatasetInfo(env_backend='list', agent_backend='numpy', env_device=None, agent_device=None,
                       horizon=np.inf, gamma=0.9, state_shape=(1,), state_dtype=np.float64,
                       action_shape=(1,), action_dtype=np.float64, policy_state_shape=(1,), n_envs=2)


def append_stateful_steps(dataset, n_steps):
    mask = np.array([True, True])
    for t in range(n_steps):
        values = 10. * np.arange(2)[:, None] + t
        step = (values, np.zeros((2, 1)), np.ones(2), values + 1, np.zeros(2, dtype=bool), np.zeros(2, dtype=bool),
                values, values + 0.5)
        dataset.append_vectorized(step, [{}, {}], mask)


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
    appended.append_batch(second)
    consumed = first.consume()

    assert len(unconsumed) == len(appended) == 4 and unconsumed.n_steps == appended.n_steps == 8
    assert len(unconsumed.get_init_states()) == len(appended.flatten().get_init_states()) == 4
    assert consumed.copy().consume().n_steps == 4
    assert VectorizedDataset(make_info(), n_steps=10).consume().n_steps == 0

    list_first = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    list_second = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(list_first, 2)
    append_stateful_steps(list_second, 2)

    assert len((list_first + list_second).get_init_states()) == 4

    drained = VectorizedDataset(make_infinite_horizon_info(), n_steps=10)
    append_stateful_steps(drained, 2)
    drained.consume()

    assert len(drained.compute_J()) == 0 and len(drained.get_init_states()) == 0 and len(drained.flatten()) == 0

    extended = consumed.copy()
    extended.append_batch(VectorizedDataset(make_info(), n_steps=10))
    filled = VectorizedDataset(make_info(), n_steps=10)
    filled.append_batch(consumed)
    empty = VectorizedDataset(make_info(), n_steps=10)
    joined = consumed + second.consume()

    assert len(extended) == 2
    assert len(filled) == 2 and np.array_equal(filled.state, consumed.state)
    assert len(consumed + empty) == 2 and len(empty + consumed) == 2
    assert len(joined) == 4 and len(joined.flatten()) == 8 and len(joined.get_init_states()) == 4

    third = VectorizedDataset(make_info(), n_steps=10)
    append_steps(third, 2)
    sliced = consumed.get_view(slice(None), copy=True)
    sliced.append_batch(third.consume())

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
        for name in ('episodes_length', 'undiscounted_return', 'discounted_return', 'get_init_states'):
            grid_value, flat_value = getattr(grid, name), getattr(flat, name)
            grid_value, flat_value = (grid_value(), flat_value()) if callable(grid_value) else (grid_value, flat_value)
            assert type(grid_value) is type(flat_value)
            assert np.array_equal(to_numpy(grid_value), to_numpy(flat_value))
        assert np.array_equal(to_numpy(grid.compute_J(.5, skip_incomplete=False)),
                              to_numpy(flat.compute_J(.5, skip_incomplete=False)))
        assert {k: to_numpy(v).tolist() for k, v in grid.compute_metrics().items()} == \
            {k: to_numpy(v).tolist() for k, v in flat.compute_metrics().items()}

    core = Core(DummyAgent(env.info, ZeroPolicy()), env, callbacks_fit=[compare])
    core.learn(quiet=True, **budget)
    view = core.evaluate(n_steps=24, quiet=True)[1:4]

    assert len(grids) == n_fits
    assert np.array_equal(to_numpy(view.compute_J(skip_incomplete=False)), np.array([5., 1., 39., 69.]))
    assert len(view.get_init_states()) == 4
    with pytest.raises(NotImplementedError):
        grids[-1].parse()
    with pytest.raises(NotImplementedError):
        grids[-1].item()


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

    assert isinstance(loaded._head, torch.Tensor)
    assert len(converted.consume().flatten()) == len(loaded.flatten()) == 6
    assert source.n_steps == int(source.mask.sum()) == 6
    assert np.array_equal(source._head, VectorizedDataset(make_info(), n_steps=10)._head)
