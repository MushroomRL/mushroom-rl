import numpy as np
import pytest
import torch

from helper.cases import needs_cuda
from helper.dummies import CountingEnv, CountingVecEnv, DummyAgent, ZeroPolicy

from mushroom_rl.core import Core, EnvInfo, AgentInfo, Dataset, Agent
from mushroom_rl.core.circular_buffer import CircularBuffer
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.spaces import Box
from mushroom_rl.core.history_manager import HistoryManager
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.policy import Policy
from mushroom_rl.rl_utils.preprocessors import Preprocessor, StandardizationPreprocessor


def _make_infos(obs_shape=(2,), act_shape=(1,)):
    obs_space = Box(np.full(obs_shape, -1.0), np.full(obs_shape, 1.0), obs_shape)
    act_space = Box(np.full(act_shape, -1.0), np.full(act_shape, 1.0), act_shape)
    env_info = EnvInfo(obs_space, act_space, gamma=0.99, horizon=100, backend='numpy')
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='numpy')
    return env_info, agent_info


def _make_manager(history_length=3, obs_shape=(2,)):
    env_info, agent_info = _make_infos(obs_shape=obs_shape)
    return HistoryManager.default_streams(env_info, agent_info, history_length=history_length)


class RecordingPolicy(Policy):
    def __init__(self, history_length):
        super().__init__('numpy')
        self._history_length = history_length
        self.windows = dict()
        self.action_windows = dict()

    def draw_action(self, state, **kwargs):
        if self._history_length > 1:
            windows = state if state.ndim == 3 else state[None]
            frames = windows[:, -1]
        else:
            windows = state if state.ndim == 2 else state[None]
            frames = windows
        action_history = kwargs.get('action_history')
        for i, frame in enumerate(frames):
            self.windows[frame.tobytes()] = windows[i].copy()
            if action_history is not None:
                self.action_windows[frame.tobytes()] = np.asarray(action_history)[i].copy()
        action = frames[:, 1:2].copy()
        return action if state.ndim == windows.ndim else action[0]


class BlockRecordingAgent(Agent):
    def __init__(self, env_info, history_length=1, action_history_length=0):
        super().__init__(env_info, RecordingPolicy(history_length), backend='numpy',
                         history_length=history_length, action_history_length=action_history_length)
        self.blocks = list()

    def fit(self, dataset):
        grid = None
        if dataset.is_vectorized:
            batch = self._history_manager.parse_history(dataset)
            grid = dict(state=np.asarray(dataset.parse().state), batch=batch, mask=batch.mask,
                        parse_state=np.asarray(self._history_manager.parse_state(dataset)), dataset=dataset.copy())
        dataset = dataset.flatten()
        state = self._history_manager.parse_state(dataset)
        batch = self._history_manager.parse_history(dataset)
        self.blocks.append(dict(dataset=dataset.copy(), parse_state=np.asarray(state), batch=batch,
                                action_history=batch.action_history, grid=grid))


def mismatching_rows(agent):
    mismatches = list()
    for k, block in enumerate(agent.blocks):
        views = [(np.asarray(block['dataset'].state), block['parse_state'], block['action_history'])]
        if block['grid'] is not None:
            grid = block['grid']
            views.append((grid['state'], grid['parse_state'], grid['batch'].action_history))
            rows, envs = np.nonzero(grid['mask'])
            order = np.argsort(envs * len(grid['mask']) + rows, kind='stable')
            for name in ('state', 'next_state', 'action_history', 'next_action_history', 'last'):
                value, expected = getattr(grid['batch'], name), getattr(block['batch'], name)
                if expected is not None and not np.array_equal(value[order], expected):
                    mismatches.append((k, name))
        for states, parse_state, action_history in views:
            for row in range(len(states)):
                key = states[row].tobytes()
                if not np.array_equal(agent.policy.windows[key], parse_state[row]):
                    mismatches.append((k, row))
                if action_history is not None and \
                        not np.array_equal(agent.policy.action_windows[key], action_history[row]):
                    mismatches.append((k, row))
    return mismatches


def test_online_assembly():
    hm = _make_manager(history_length=4)
    assert hm.history_length == 4

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset()

    stacked_1, _ = hm(np.array([1.0, 1.0]))
    assert stacked_1.shape == (3, 2)
    assert np.allclose(stacked_1, np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]))

    stacked_2, _ = hm(np.array([2.0, 2.0]))
    assert np.allclose(stacked_2, np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset()
    hm(np.array([1.0, 1.0]))
    hm(np.array([2.0, 2.0]))

    hm.reset()
    stacked, _ = hm(np.array([5.0, 5.0]))
    assert np.allclose(stacked, np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]]))

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset_vectorized(np.array([True, True]))

    stacked, _ = hm(np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert stacked.shape == (2, 3, 2)
    assert np.allclose(stacked[:, -1], np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert np.allclose(stacked[:, :-1], 0.0)

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset_vectorized(np.array([True, True]))
    hm(np.array([[1.0, 1.0], [2.0, 2.0]]))
    hm(np.array([[3.0, 3.0], [4.0, 4.0]]))

    hm.reset_vectorized(np.array([True, False]))

    stacked, _ = hm(np.array([[7.0, 7.0], [8.0, 8.0]]))
    assert np.allclose(stacked[0], np.array([[0.0, 0.0], [0.0, 0.0], [7.0, 7.0]]))
    assert np.allclose(stacked[1], np.array([[2.0, 2.0], [4.0, 4.0], [8.0, 8.0]]))

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset_vectorized(np.array([True, True]))
    hm(np.array([[1.0, 1.0], [2.0, 2.0]]))

    stacked_1, _ = hm(np.array([[3.0, 3.0], [4.0, 4.0]]))
    expected_stacked_1 = stacked_1.copy()

    hm.reset_vectorized(np.array([True, False]))

    assert np.allclose(stacked_1, expected_stacked_1)

    hm = _make_manager(history_length=3, obs_shape=(2,))
    hm.reset()

    stacked_1, _ = hm(np.array([1.0, 1.0]))
    expected_stacked_1 = stacked_1.copy()

    hm(np.array([2.0, 2.0]))

    assert np.allclose(stacked_1, expected_stacked_1)


def test_online_offline():
    history_length = 3
    obs_shape = (2,)
    states = np.arange(10, dtype=float).reshape(5, 2)

    hm = _make_manager(history_length=history_length, obs_shape=obs_shape)
    hm.reset()
    online = np.stack([hm(s)[0] for s in states])

    last = np.zeros(5)
    last[-1] = 1.0
    anchors = np.arange(5)
    offline = hm.build_history('obs_history', states, last, anchors)

    assert offline.shape == (5, history_length, *obs_shape)
    assert np.allclose(online, offline)

    history_length = 3
    states = np.arange(5, dtype=float).reshape(5, 1)
    last = np.zeros(5)
    last[2] = 1.0

    hm = _make_manager(history_length=history_length, obs_shape=(1,))

    online = []
    hm.reset()
    for t in range(5):
        if t > 0 and last[t - 1]:
            hm.reset()
        online.append(hm(states[t])[0])
    online = np.stack(online)

    offline = hm.build_history('obs_history', states, last, np.arange(5))

    assert np.allclose(online, offline)
    assert np.allclose(offline[3], np.array([[0.0], [0.0], [3.0]]))
    assert np.allclose(offline[4], np.array([[0.0], [3.0], [4.0]]))

    history_length = 3
    states = np.arange(10, dtype=float).reshape(5, 2)
    last = np.zeros(5)
    last[2] = 1.0

    hm = _make_manager(history_length=history_length, obs_shape=(2,))
    offline = hm.build_history('obs_history', states, last, np.array([4]))

    assert np.allclose(offline[0], np.array([[0.0, 0.0], states[3], states[4]]))

    history_length = 3
    states = np.arange(6, dtype=float).reshape(6, 1)
    last = np.zeros(6)
    last[2] = 1.0

    hm = _make_manager(history_length=history_length, obs_shape=(1,))
    indexed = hm.build_history('obs_history', states, last, np.arange(6))
    all_anchors = hm.build_history('obs_history', states, last)

    assert all_anchors.shape == (6, history_length, 1)
    assert np.allclose(indexed, all_anchors)

    actions = np.arange(6, dtype=float).reshape(6, 1)
    last = np.zeros(6)
    last[2] = 1.0

    hm = _make_action_manager(action_history_length=2)
    indexed = hm.build_history('action_history', actions, last, np.arange(6))
    all_anchors = hm.build_history('action_history', actions, last)

    assert np.allclose(indexed, all_anchors)


def test_streams():
    env_info, agent_info = _make_infos(act_shape=(2,))
    hm = HistoryManager(env_info, agent_info, streams={'action_history': {'length': 2, 'shape': (2,), 'dtype': float}})
    hm.reset()

    state_0, kwargs_0 = hm(np.array([.5, -.5]))
    assert np.array_equal(state_0, np.array([.5, -.5]))
    assert kwargs_0['action_history'].shape == (2, 2)
    assert np.allclose(kwargs_0['action_history'], 0.0)

    hm.record_action(np.array([1.0, 1.0]))
    _, kwargs_1 = hm(np.zeros(2))
    assert np.allclose(kwargs_1['action_history'], np.array([[0.0, 0.0], [1.0, 1.0]]))

    hm.record_action(np.array([2.0, 2.0]))
    _, kwargs_2 = hm(np.zeros(2))
    assert np.allclose(kwargs_2['action_history'], np.array([[1.0, 1.0], [2.0, 2.0]]))

    env_info, agent_info = _make_infos(obs_shape=(2,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=2)
    hm.add_stream('command', length=3, shape=(1,), dtype=float)
    hm.reset()

    state, kwargs = hm(np.array([1.0, 1.0]), command=np.array([7.0]))
    assert state.shape == (2, 2)
    assert set(kwargs.keys()) == {'command'}
    assert kwargs['command'].shape == (3, 1)
    assert np.allclose(kwargs['command'], np.array([[0.0], [0.0], [7.0]]))

    _, kwargs = hm(np.array([2.0, 2.0]), command=np.array([8.0]))
    assert np.allclose(kwargs['command'], np.array([[0.0], [7.0], [8.0]]))

    _, kwargs = hm(np.array([3.0, 3.0]))
    assert np.allclose(kwargs['command'], np.array([[7.0], [8.0], [0.0]]))

    env_info, agent_info = _make_infos()
    hm = HistoryManager(env_info, agent_info, streams={'foo': {'length': 2, 'shape': (1,), 'dtype': float}})
    hm.reset()

    state, kwargs = hm(np.array([.5, -.5]), foo=np.array([5.0]))
    assert np.array_equal(state, np.array([.5, -.5]))
    assert np.allclose(kwargs['foo'], np.array([[0.0], [5.0]]))

    env_info, agent_info = _make_infos()
    hm_action = HistoryManager.default_streams(env_info, agent_info, action_history_length=2)
    assert hm_action.uses_action

    hm_other = HistoryManager(env_info, agent_info, streams={'command': {'length': 2, 'shape': (1,), 'dtype': float}})
    assert not hm_other.uses_action

    with pytest.raises(AssertionError):
        HistoryManager(env_info, agent_info, streams={'obs_history': {'length': 2, 'shape': (3,), 'dtype': float}})
    with pytest.raises(AssertionError):
        HistoryManager(env_info, agent_info, streams={'obs_history': {'length': 2, 'shape': (2,), 'dtype': int}})
    with pytest.raises(AssertionError):
        HistoryManager(env_info, agent_info,
                       streams={'action_history': {'length': 2, 'shape': (2,), 'dtype': float, 'offset': 1}})

    env_info, agent_info = _make_infos(obs_shape=(2,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3, action_history_length=2)
    hm.reset()

    hm.record_action(np.array([5.0]))
    state, kwargs = hm(np.array([1.0, 1.0]))

    assert set(kwargs.keys()) == {'action_history'}
    assert state.shape == (3, 2)
    assert kwargs['action_history'].shape == (2, 1)
    assert np.allclose(state[-1], np.array([1.0, 1.0]))
    assert np.allclose(kwargs['action_history'][-1], np.array([5.0]))


def _make_action_manager(action_history_length):
    env_info, agent_info = _make_infos(act_shape=(1,))
    return HistoryManager.default_streams(env_info, agent_info, action_history_length=action_history_length)


def test_previous_action():
    actions = np.arange(5, dtype=float).reshape(5, 1)
    last = np.zeros(5)
    last[-1] = 1.0

    hm = _make_action_manager(action_history_length=2)
    hm.reset()
    online = []
    for t in range(5):
        _, kwargs = hm(np.zeros(2))
        online.append(kwargs['action_history'])
        hm.record_action(actions[t])
    online = np.stack(online)

    offline = hm.build_history('action_history', actions, last, np.arange(5))

    assert online.shape == (5, 2, 1)
    assert np.allclose(online, offline)

    actions = np.arange(5, dtype=float).reshape(5, 1)
    last = np.zeros(5)
    last[1] = 1.0

    hm = _make_action_manager(action_history_length=2)
    offline = hm.build_history('action_history', actions, last, np.arange(5))

    assert np.allclose(offline[2], np.array([[0.0], [0.0]]))
    assert np.allclose(offline[3], np.array([[0.0], [2.0]]))

    actions = np.arange(5, dtype=float).reshape(5, 1)
    last = np.zeros(5)
    last[2] = 1.0

    hm = _make_action_manager(action_history_length=2)

    online = []
    hm.reset()
    for t in range(5):
        if t > 0 and last[t - 1]:
            hm.reset()
        _, kwargs = hm(np.zeros(2))
        online.append(kwargs['action_history'])
        hm.record_action(actions[t])
    online = np.stack(online)

    offline = hm.build_history('action_history', actions, last, np.arange(5))

    assert online.shape == (5, 2, 1)
    assert np.allclose(online, offline)
    assert np.allclose(online[3], np.array([[0.0], [0.0]]))
    assert np.allclose(online[4], np.array([[0.0], [3.0]]))

    actions = np.arange(4, dtype=float).reshape(4, 1)
    last = np.zeros(4)
    last[-1] = 1.0

    hm = _make_action_manager(action_history_length=1)
    hm.reset()
    online = []
    for t in range(4):
        _, kwargs = hm(np.zeros(2))
        online.append(kwargs['action_history'])
        hm.record_action(actions[t])
    online = np.stack(online)

    offline = hm.build_history('action_history', actions, last, np.arange(4))

    assert online.shape == (4, 1)
    assert offline.shape == (4, 1)
    assert np.allclose(online, offline)
    assert np.allclose(online, np.array([[0.0], [0.0], [1.0], [2.0]]))


def _nstep_positions(hm, dataset, gamma, n_steps_return, anchor_idxs=None):
    _, _, reward, _, absorbing, last = dataset.parse()
    _, anchor, endpoint = hm.build_nstep_return(reward, absorbing, last, anchor_idxs, gamma, n_steps_return)
    return anchor, endpoint


def _make_dataset(states, actions, rewards, next_states, absorbing, last, gamma=0.99, backend='numpy'):
    return Dataset.from_array(states, actions, rewards, next_states, absorbing, last,
                              horizon=100, gamma=gamma, backend=backend)


def test_parse_history():
    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=2, action_history_length=2)

    states = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    actions = np.array([[10.0], [11.0], [12.0], [13.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4])
    next_states = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    batch = hm.parse_history(dataset)
    state, action, reward, next_state, absorb, lst = batch

    assert state.shape == (4, 2, 2)
    assert np.allclose(state, np.array([[[0.0, 0.0], [0.0, 0.0]],
                                        [[0.0, 0.0], [1.0, 1.0]],
                                        [[1.0, 1.0], [2.0, 2.0]],
                                        [[2.0, 2.0], [3.0, 3.0]]]))
    assert np.allclose(action, actions)
    assert np.allclose(reward, rewards)
    assert np.allclose(next_state, np.array([[[0.0, 0.0], [1.0, 1.0]],
                                             [[1.0, 1.0], [2.0, 2.0]],
                                             [[2.0, 2.0], [3.0, 3.0]],
                                             [[3.0, 3.0], [4.0, 4.0]]]))
    assert np.allclose(absorb, absorbing)
    assert np.allclose(lst, last)
    assert np.allclose(batch.action_history, np.array([[[0.0], [0.0]],
                                                       [[0.0], [10.0]],
                                                       [[10.0], [11.0]],
                                                       [[11.0], [12.0]]]))

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)

    states = np.array([[0.0, 0.0], [1.0, 1.0]])
    actions = np.array([[10.0], [11.0]])
    rewards = np.array([0.1, 0.2])
    next_states = np.array([[1.0, 1.0], [2.0, 2.0]])
    absorbing = np.array([0.0, 1.0])
    last = np.array([0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    batch = hm.parse_history(dataset)
    state, action, reward, next_state, absorb, lst = batch

    assert batch.action_history is None and batch.next_action_history is None
    assert np.allclose(state, states)
    assert np.allclose(next_state, next_states)

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=2, action_history_length=2)

    states = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    actions = np.array([[10.0], [11.0], [12.0], [13.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4])
    next_states = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    batch = hm.parse_history(dataset, to='torch')
    state, action, reward, next_state, absorb, lst = batch

    assert isinstance(state, torch.Tensor)
    assert isinstance(batch.action_history, torch.Tensor)
    assert torch.allclose(state, torch.tensor([[[0.0, 0.0], [0.0, 0.0]],
                                               [[0.0, 0.0], [1.0, 1.0]],
                                               [[1.0, 1.0], [2.0, 2.0]],
                                               [[2.0, 2.0], [3.0, 3.0]]]))
    assert torch.allclose(batch.action_history, torch.tensor([[[0.0], [0.0]],
                                                              [[0.0], [10.0]],
                                                              [[10.0], [11.0]],
                                                              [[11.0], [12.0]]]))

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3, action_history_length=2)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[0.4, 0.8], [0.6, 1.2], [0.5, 0.9]])
    actions = np.array([[1.0], [2.0], [3.0]])
    rewards = np.array([0.1, 0.2, 0.3])
    next_states = states + 0.1
    absorbing = np.array([0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    native = hm.parse_history(dataset)
    batch = hm.parse_history(dataset, to='torch')
    state, action, reward, next_state, absorb, lst = batch

    assert all(isinstance(x, torch.Tensor) for x in (state, action, reward, next_state, absorb, lst))
    assert isinstance(batch.action_history, torch.Tensor)
    assert np.allclose(state.numpy(), native.state)
    assert np.allclose(next_state.numpy(), native.next_state)
    assert np.allclose(batch.action_history.numpy(), native.action_history)
    assert np.allclose(hm.parse_state(dataset, to='torch').numpy(), hm.parse_state(dataset))
    assert np.allclose(hm.parse_initial_state(dataset, to='torch').numpy(), hm.parse_initial_state(dataset))

    anchors = np.arange(3)
    circular = hm.parse_history(dataset, anchor_idxs=anchors, to='torch').state
    nstep = hm.parse_nstep_history(dataset, gamma=0.9, n_steps_return=2, to='torch').state
    nstep_circular = hm.parse_nstep_history(dataset, gamma=0.9, n_steps_return=2, anchor_idxs=anchors, to='torch').state

    assert isinstance(circular, torch.Tensor)
    assert isinstance(nstep, torch.Tensor)
    assert isinstance(nstep_circular, torch.Tensor)
    assert np.allclose(circular.numpy(), hm.parse_history(dataset, anchor_idxs=anchors).state)
    assert np.allclose(nstep.numpy(), hm.parse_nstep_history(dataset, gamma=0.9, n_steps_return=2).state)
    assert np.allclose(nstep_circular.numpy(),
                       hm.parse_nstep_history(dataset, gamma=0.9, n_steps_return=2, anchor_idxs=anchors).state)


def test_parse_nstep():
    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)

    states = np.arange(6, dtype=float).reshape(6, 1)
    actions = np.arange(6, dtype=float).reshape(6, 1)
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last, gamma=0.5)

    state, action, reward, next_state, absorb, lst = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=3)

    assert np.allclose(reward, np.array([2.75, 4.5, 6.25, 8.0, 8.0, 6.0]))
    assert np.allclose(next_state.ravel(), np.array([3.0, 4.0, 5.0, 6.0, 6.0, 6.0]))
    assert np.allclose(absorb, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
    assert np.allclose(lst, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
    assert np.allclose(action, actions)

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)

    states = np.arange(6, dtype=float).reshape(6, 1)
    actions = np.arange(6, dtype=float).reshape(6, 1)
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last, gamma=0.5)

    anchors = np.array([0, 3])
    state, action, reward, next_state, absorb, lst = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=3,
                                                                            anchor_idxs=anchors)

    assert np.allclose(reward, np.array([2.75, 8.0]))
    assert np.allclose(next_state.ravel(), np.array([3.0, 6.0]))
    assert np.allclose(absorb, np.array([0.0, 1.0]))

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)

    states = np.arange(6, dtype=float).reshape(6, 1)
    actions = np.arange(6, dtype=float).reshape(6, 1)
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last, gamma=0.5)

    state, action, reward, next_state, absorb, lst = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=1)

    assert np.allclose(reward, rewards)
    assert np.allclose(next_state.ravel(), next_states.ravel())

    hm = _make_manager(history_length=1, obs_shape=(1,))
    two_rows = _make_dataset(np.array([[0.], [1.]]), np.zeros((2, 1)), np.ones(2), np.array([[1.], [2.]]),
                             np.array([False, True]), np.array([False, True]))
    one_row = _make_dataset(np.array([[0.]]), np.zeros((1, 1)), np.ones(1), np.array([[1.]]),
                            np.array([True]), np.array([True]))

    batch = hm.parse_nstep_history(two_rows, gamma=0.5, n_steps_return=3)
    indexed_batch = hm.parse_nstep_history(two_rows, gamma=0.5, n_steps_return=3, anchor_idxs=np.arange(2))
    single_reward = hm.parse_nstep_history(one_row, gamma=0.5, n_steps_return=2).reward

    for b in (batch, indexed_batch):
        assert np.array_equal(b.state.ravel(), np.array([0., 1.]))
        assert np.array_equal(b.reward, np.array([1.5, 1.]))
        assert np.array_equal(b.next_state.ravel(), np.array([2., 2.]))
        assert np.array_equal(b.absorbing, np.array([True, True])) and np.array_equal(b.last, np.array([True, True]))
    assert np.array_equal(single_reward, np.array([1.]))

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)

    states = np.arange(5, dtype=float).reshape(5, 1)
    actions = np.arange(5, dtype=float).reshape(5, 1)
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    last = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last, gamma=0.5)

    state, action, reward, next_state, absorb, lst = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=3)

    assert np.allclose(reward, np.array([2.75, 3.5, 3.0]))
    assert np.allclose(next_state.ravel(), np.array([3.0, 3.0, 3.0]))
    assert np.allclose(absorb, np.array([1.0, 1.0, 1.0]))
    assert np.allclose(lst, np.array([1.0, 1.0, 1.0]))
    assert np.allclose(action.ravel(), np.array([0.0, 1.0, 2.0]))

    for env_backend in ('numpy', 'list'):
        grid = VectorizedDataset(DataBufferInfo(env_backend=env_backend, agent_backend='numpy', env_device=None,
                                                agent_device=None, horizon=100, gamma=0.5, state_shape=(1,),
                                                state_dtype=np.float64, action_shape=(1,), action_dtype=np.float64,
                                                policy_state_shape=None, n_envs=2), n_steps=6)
        for t in range(3):
            state = 100. * np.arange(2)[:, None] + t
            grid.append_vectorized((state, np.zeros((2, 1)), np.arange(2) + 10. * t, state + 1,
                                    np.zeros(2, dtype=bool), np.zeros(2, dtype=bool)), {}, np.ones(2, dtype=bool))
        batch = hm.parse_nstep_history(grid, gamma=0.5, n_steps_return=2)
        anchored = hm.parse_nstep_history(grid, gamma=0.5, n_steps_return=2, anchor_idxs=np.array([3, 0]))
        short = hm.parse_nstep_history(grid, gamma=0.5, n_steps_return=5)

        assert np.array_equal(batch.reward, np.array([5., 6.5, 20., 21.5]))
        assert np.array_equal(batch.next_state.ravel(), np.array([2., 102., 3., 103.]))
        assert np.array_equal(anchored.reward, np.array([21.5, 5.]))
        assert np.array_equal(anchored.next_state.ravel(), np.array([103., 2.]))
        assert len(short.reward) == 0


def test_next_action_history():
    act_space = Box(np.full((1,), -1.0), np.full((1,), 1.0), (1,))
    obs_space = Box(np.full((1,), -1.0), np.full((1,), 1.0), (1,))
    env_info = EnvInfo(obs_space, act_space, gamma=0.99, horizon=100, backend='torch')
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='torch')
    hm = HistoryManager.default_streams(env_info, agent_info, action_history_length=2)
    actions = torch.tensor([[10.], [11.], [12.], [13.], [14.]])
    last = torch.tensor([False, False, True, False, True])
    dataset = Dataset.from_array(torch.zeros(5, 1), actions, torch.zeros(5), torch.zeros(5, 1), last, last,
                                 backend='torch')
    buffer = CircularBuffer(dataset._dataset_info, 5)
    buffer.append(dataset)

    batch = hm.parse_history(dataset)
    anchored = hm.parse_history(dataset, anchor_idxs=torch.tensor([1, 3]))
    nstep = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=2)
    circular = hm.parse_history(buffer)
    circular_nstep = hm.parse_nstep_history(buffer, gamma=0.5, n_steps_return=2, anchor_idxs=torch.tensor([0, 3]))

    expected = torch.tensor([[[0.], [10.]], [[10.], [11.]], [[11.], [12.]], [[0.], [13.]], [[13.], [14.]]])
    assert batch.next_action_history.shape == (5, 2, 1)
    assert torch.allclose(batch.next_action_history, expected)
    assert torch.equal(batch.next_action_history[:-1][~last[:-1]], batch.action_history[1:][~last[:-1]])
    assert torch.equal(anchored.next_action_history, expected[[1, 3]])
    assert torch.equal(nstep.next_action_history, expected[[1, 2, 2, 4, 4]])
    assert torch.equal(circular.next_action_history, expected)
    assert torch.equal(circular_nstep.next_action_history, expected[[1, 4]])


def test_parse_policy_state():
    hm = _make_manager(history_length=1, obs_shape=(1,))
    states = np.arange(5, dtype=float).reshape(5, 1)
    last = np.array([False, False, True, False, True])
    dataset = Dataset.from_array(states, np.zeros((5, 1)), np.ones(5), states + 1, last, last,
                                 policy_state=10. * states, policy_next_state=10. * states + 5., gamma=0.5)
    stateless = Dataset.from_array(states, np.zeros((5, 1)), np.ones(5), states + 1, last, last, gamma=0.5)
    buffer = CircularBuffer(dataset._dataset_info, 5)
    buffer.append(dataset)
    stateless_buffer = CircularBuffer(stateless._dataset_info, 5)
    stateless_buffer.append(stateless)

    full = hm.parse_history(dataset, get_policy_state=True)
    anchored = hm.parse_history(dataset, anchor_idxs=np.array([1, 3]), get_policy_state=True)
    nstep = hm.parse_nstep_history(dataset, gamma=0.5, n_steps_return=2, get_policy_state=True)
    circular_nstep = hm.parse_nstep_history(buffer, gamma=0.5, n_steps_return=2, anchor_idxs=np.array([0, 3]),
                                            get_policy_state=True)

    assert hm.parse_history(dataset).policy_state is None
    assert np.array_equal(full.policy_state[:, 0], np.array([0., 10., 20., 30., 40.]))
    assert np.array_equal(full.next_policy_state[:, 0], np.array([5., 15., 25., 35., 45.]))
    assert np.array_equal(anchored.policy_state[:, 0], np.array([10., 30.]))
    assert np.array_equal(nstep.policy_state[:, 0], np.array([0., 10., 20., 30., 40.]))
    assert np.array_equal(nstep.next_policy_state[:, 0], np.array([15., 25., 25., 45., 45.]))
    assert np.array_equal(circular_nstep.policy_state[:, 0], np.array([0., 30.]))
    assert np.array_equal(circular_nstep.next_policy_state[:, 0], np.array([15., 45.]))
    with pytest.raises(AssertionError):
        hm.parse_history(stateless, get_policy_state=True)
    with pytest.raises(AssertionError):
        hm.parse_history(stateless_buffer, get_policy_state=True)


def _make_fitted_preprocessor(obs_shape=(2,), backend='numpy'):
    obs_space = Box(np.full(obs_shape, -1.0), np.full(obs_shape, 1.0), obs_shape)
    act_space = Box(np.full((1,), -1.0), np.full((1,), 1.0), (1,))
    env_info = EnvInfo(obs_space, act_space, gamma=0.99, horizon=100)
    preprocessor = StandardizationPreprocessor(env_info, backend=backend)
    samples = np.array([[4.0, 8.0], [6.0, 12.0]])
    preprocessor.update(torch.from_numpy(samples) if backend == 'torch' else samples)
    return preprocessor


def test_preprocessed_stacking():
    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0]])
    actions = np.array([[1.0], [2.0]])
    rewards = np.array([0.1, 0.2])
    next_states = np.array([[6.0, 12.0], [8.0, 16.0]])
    absorbing = np.array([0.0, 1.0])
    last = np.array([0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state = hm.parse_state(dataset)

    assert state.shape == (2, 3, 2)
    assert np.allclose(state[0, :2], 0.0)
    assert np.allclose(state[1, 0], 0.0)
    assert not np.allclose(state[0, 2], 0.0)

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0], [5.0, 9.0]])
    actions = np.array([[1.0], [2.0], [3.0]])
    rewards = np.array([0.1, 0.2, 0.3])
    next_states = np.array([[6.0, 12.0], [5.0, 9.0], [7.0, 11.0]])
    absorbing = np.array([0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    hm.reset()
    online = np.array([hm(state)[0] for state in states])

    assert np.allclose(online, hm.parse_state(dataset))

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0], [5.0, 9.0], [7.0, 11.0]])
    last = np.array([0.0, 0.0, 1.0, 0.0])

    flat_path = hm.build_history('obs_history', states, last)
    gather_path = hm.build_history('obs_history', states, last, np.arange(4))

    assert np.allclose(flat_path, gather_path)

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=4)
    preprocessor = StandardizationPreprocessor(env_info)
    hm.add_preprocessor(preprocessor)

    states = np.array([[4.0, 8.0], [6.0, 12.0], [5.0, 9.0], [7.0, 11.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    hm.update_preprocessors(dataset)

    assert preprocessor._obs_runstand.mean.shape == (2,)
    assert preprocessor._obs_runstand._n == 5
    assert np.allclose(preprocessor._obs_runstand.mean, np.array([4.4, 8.0]))


def test_parse_state():
    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0], [5.0, 9.0]])
    actions = np.array([[1.0], [2.0], [3.0]])
    rewards = np.array([0.1, 0.2, 0.3])
    next_states = states + 1.0
    absorbing = np.array([0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state, _, _, _, _, _ = hm.parse_history(dataset)

    assert np.allclose(hm.parse_state(dataset), state)

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0], [5.0, 9.0], [7.0, 11.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4])
    next_states = states + 1.0
    absorbing = np.array([0.0, 1.0, 0.0, 1.0])
    last = np.array([0.0, 1.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    initial = hm.parse_initial_state(dataset)

    assert initial.shape == (2, 3, 2)
    assert np.allclose(initial, hm.parse_state(dataset)[[0, 2]])

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)
    hm.add_preprocessor(_make_fitted_preprocessor())

    states = np.array([[4.0, 8.0], [6.0, 12.0]])
    actions = np.array([[1.0], [2.0]])
    rewards = np.array([0.1, 0.2])
    next_states = states + 1.0
    absorbing = np.array([1.0, 1.0])
    last = np.array([1.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    assert np.allclose(hm.parse_initial_state(dataset), hm.preprocess(states))

    env_info, _ = _make_infos(obs_shape=(2,), act_shape=(1,))
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='torch')
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(_make_fitted_preprocessor(backend='torch'))

    states = np.array([[4.0, 8.0], [6.0, 12.0]])
    actions = np.array([[1.0], [2.0]])
    rewards = np.array([0.1, 0.2])
    next_states = states + 1.0
    absorbing = np.array([0.0, 1.0])
    last = np.array([0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state = hm.parse_state(dataset)

    assert isinstance(state, torch.Tensor)
    assert state.shape == (2, 3, 2)
    assert torch.allclose(state, torch.tensor(np.load('tests/core/data/test_parse_state.npy'),
                                              dtype=state.dtype))


def test_add_preprocessor():
    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info)
    first = _make_fitted_preprocessor()
    second = _make_fitted_preprocessor()

    hm.add_preprocessor(first)
    hm.add_preprocessor(second)

    assert hm.preprocessors == [first, second]
    assert np.allclose(hm.preprocess(np.array([[4.0, 8.0]])), second(first(np.array([[4.0, 8.0]]))))

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    preprocessor = StandardizationPreprocessor(env_info)
    hm.add_preprocessor(preprocessor)

    states = np.array([[0.4, 0.8], [0.6, 1.2], [0.5, 0.9]])
    actions = np.array([[1.0], [2.0], [3.0]])
    rewards = np.array([0.1, 0.2, 0.3])
    next_states = states + 0.1
    absorbing = np.array([0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    expected_old = preprocessor(states)
    state_old = hm.parse_state(dataset)

    hm.update_preprocessors(dataset)

    state, _, _, next_state, _, _ = hm.parse_history(dataset)

    assert not np.allclose(preprocessor(states), expected_old)
    assert np.allclose(state_old[:, -1], expected_old)
    assert np.allclose(state[:, -1], preprocessor(states))
    assert np.allclose(next_state[:, -1], preprocessor(next_states))

    obs_space = Box(np.full((2,), -1.0), np.full((2,), 1.0), (2,))
    act_space = Box(np.full((1,), -1.0), np.full((1,), 1.0), (1,))
    env_info = EnvInfo(obs_space, act_space, gamma=0.99, horizon=100, backend='numpy')
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='torch')
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    with pytest.raises(AssertionError):
        hm.add_preprocessor(StandardizationPreprocessor(env_info))

    hm.add_preprocessor(StandardizationPreprocessor(env_info, backend='torch'))

    assert len(hm.preprocessors) == 1

    env_info, agent_info = _make_infos(obs_shape=(2,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    class Identity(Preprocessor):
        def __call__(self, obs):
            return obs

    preprocessor = Identity()
    assert preprocessor.backend_name == 'numpy'
    assert preprocessor.device is None

    hm.add_preprocessor(preprocessor)

    assert hm.preprocessors == [preprocessor]


def test_next_state_window():
    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    states = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    next_states = np.array([[11.0], [12.0], [13.0], [14.0], [15.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state, _, _, next_state, _, _ = hm.parse_history(dataset)

    assert np.allclose(state[:, :, 0], np.array([[0.0, 0.0, 10.0],
                                                 [0.0, 10.0, 11.0],
                                                 [10.0, 11.0, 12.0],
                                                 [11.0, 12.0, 13.0],
                                                 [12.0, 13.0, 14.0]]))
    assert np.allclose(next_state[:, :, 0], np.array([[0.0, 10.0, 11.0],
                                                      [10.0, 11.0, 12.0],
                                                      [11.0, 12.0, 13.0],
                                                      [12.0, 13.0, 14.0],
                                                      [13.0, 14.0, 15.0]]))

    circular = hm.parse_history(dataset, anchor_idxs=np.arange(5)).next_state

    assert np.allclose(circular, next_state)

    buffer = CircularBuffer(dataset._dataset_info, 5)
    buffer.append(dataset)

    for parsed, anchored in [(hm.parse_history(buffer), hm.parse_history(buffer, anchor_idxs=np.arange(5))),
                             (hm.parse_nstep_history(buffer, gamma=0.5, n_steps_return=2),
                              hm.parse_nstep_history(buffer, gamma=0.5, n_steps_return=2, anchor_idxs=np.arange(5)))]:
        assert parsed.action_history is None and anchored.action_history is None
        assert all(np.array_equal(x, y) for x, y in zip(parsed, anchored))

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    states = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    next_states = np.array([[11.0], [12.0], [13.0], [14.0], [15.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    hm.reset()
    online = np.stack([hm(observation)[0] for observation in np.concatenate([states, next_states[-1:]])])

    state, _, _, next_state, _, _ = hm.parse_history(dataset)

    assert np.allclose(state, online[:-1])
    assert np.allclose(next_state, online[1:])

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    states = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    next_states = np.array([[11.0], [12.0], [13.0], [14.0], [15.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state, _, _, next_state, _, _ = hm.parse_nstep_history(dataset, gamma=0.99, n_steps_return=2)

    assert np.allclose(state[:, :, 0], np.array([[0.0, 0.0, 10.0],
                                                 [0.0, 10.0, 11.0],
                                                 [10.0, 11.0, 12.0],
                                                 [11.0, 12.0, 13.0],
                                                 [12.0, 13.0, 14.0]]))
    assert np.allclose(next_state[:, :, 0], np.array([[10.0, 11.0, 12.0],
                                                      [11.0, 12.0, 13.0],
                                                      [12.0, 13.0, 14.0],
                                                      [13.0, 14.0, 15.0],
                                                      [13.0, 14.0, 15.0]]))

    env_info, agent_info = _make_infos(obs_shape=(1,), act_shape=(1,))
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)

    states = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
    actions = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    next_states = np.array([[11.0], [12.0], [13.0], [14.0], [15.0]])
    absorbing = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    last = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last)

    state, _, _, next_state, _, _ = hm.parse_nstep_history(dataset, gamma=0.99, n_steps_return=1)
    parsed_state, _, _, parsed_next_state, _, _ = hm.parse_history(dataset)

    assert np.allclose(state, parsed_state)
    assert np.allclose(next_state, parsed_next_state)


@needs_cuda()
def test_preprocessor_device():
    env_info, _ = _make_infos(obs_shape=(2,), act_shape=(1,))
    agent_info = AgentInfo(is_episodic=False, policy_state_shape=None, backend='torch', device='cuda')
    hm = HistoryManager.default_streams(env_info, agent_info, history_length=3)
    hm.add_preprocessor(StandardizationPreprocessor(env_info, backend='torch', device='cuda'))

    states = torch.tensor([[4.0, 8.0], [6.0, 12.0]], device='cuda')
    actions = torch.tensor([[1.0], [2.0]], device='cuda')
    rewards = torch.tensor([0.1, 0.2], device='cuda')
    next_states = torch.tensor([[6.0, 12.0], [8.0, 16.0]], device='cuda')
    absorbing = torch.tensor([0.0, 1.0], device='cuda')
    last = torch.tensor([0.0, 1.0], device='cuda')
    dataset = _make_dataset(states, actions, rewards, next_states, absorbing, last, backend='torch')

    hm.update_preprocessors(dataset)
    state = hm.parse_state(dataset)

    assert state.device.type == 'cuda'
    assert hm.preprocessors[0]._obs_runstand.mean.device.type == 'cuda'


def test_preprocessor_grid():
    env = CountingVecEnv(n_envs=3, horizon=2)
    agent = DummyAgent(env.info, ZeroPolicy())
    grid_hm = HistoryManager.default_streams(env.info, agent.info)
    grid_hm.add_preprocessor(StandardizationPreprocessor(env.info))
    flat_hm = HistoryManager.default_streams(env.info, agent.info)
    flat_hm.add_preprocessor(StandardizationPreprocessor(env.info))
    grid = Core(agent, env).evaluate(n_steps=7, quiet=True)

    grid_hm.update_preprocessors(grid)
    flat_hm.update_preprocessors(grid.flatten())

    assert grid.n_steps == 7 and not bool(np.asarray(grid.mask).all())
    assert np.allclose(grid_hm.preprocessors[0]._obs_runstand.mean, flat_hm.preprocessors[0]._obs_runstand.mean)
    assert np.allclose(grid_hm.preprocessors[0]._obs_runstand.std, flat_hm.preprocessors[0]._obs_runstand.std)


def test_fit_blocks():
    env = CountingEnv(horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=40, n_steps_per_fit=8, quiet=True)

    assert len(agent.blocks) == 5
    assert mismatching_rows(agent) == []
    assert np.array_equal(agent.blocks[1]['parse_state'][0], np.array([[0., 6., 6.], [0., 7., 7.], [0., 8., 8.]]))
    assert np.array_equal(agent.blocks[1]['parse_state'][2], np.array([[0., 0., 0.], [0., 0., 0.], [0., 11., 0.]]))
    assert len(agent.blocks[0]['dataset'].history_state) == 0
    assert np.array_equal(agent.blocks[1]['dataset'].history_state.positions, np.array([0]))

    env = CountingEnv(horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=12, n_steps_per_fit=1, quiet=True)

    assert len(agent.blocks) == 12
    assert mismatching_rows(agent) == []
    assert np.array_equal(agent.blocks[5]['parse_state'][0], np.array([[0., 3., 3.], [0., 4., 4.], [0., 5., 5.]]))
    assert np.array_equal(agent.blocks[10]['parse_state'][0], np.array([[0., 0., 0.], [0., 0., 0.], [0., 11., 0.]]))

    env = CountingVecEnv(3, horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=81, n_steps_per_fit=27, quiet=True)

    assert len(agent.blocks) == 3
    assert mismatching_rows(agent) == []
    assert np.array_equal(agent.blocks[1]['parse_state'][9], np.array([[1., 7., 7.], [1., 8., 8.], [1., 9., 9.]]))
    assert np.array_equal(agent.blocks[1]['parse_state'][10], np.array([[0., 0., 0.], [0., 0., 0.], [1., 11., 0.]]))
    assert np.array_equal(agent.blocks[1]['dataset'].history_state.positions, np.array([0, 9, 18]))

    env = CountingVecEnv(3, horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=100, n_steps_per_fit=25, quiet=True)

    assert len(agent.blocks) == 4
    assert mismatching_rows(agent) == []

    env = CountingVecEnv(3, horizon=4)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_episodes=5, n_episodes_per_fit=2, quiet=True)

    assert len(agent.blocks) == 2
    assert mismatching_rows(agent) == []


def test_block_start():
    env = CountingVecEnv(2, horizon=10)
    agent = BlockRecordingAgent(env.info, action_history_length=2)
    core = Core(agent, env)

    core.learn(n_steps=40, n_steps_per_fit=10, quiet=True)

    assert len(agent.blocks) == 4
    assert mismatching_rows(agent) == []
    assert np.array_equal(agent.blocks[1]['action_history'][0], np.array([[3.], [4.]]))
    assert np.array_equal(agent.blocks[1]['action_history'][5], np.array([[3.], [4.]]))

    env = CountingVecEnv(2, horizon=10)
    agent = BlockRecordingAgent(env.info, action_history_length=1)
    core = Core(agent, env)

    core.learn(n_steps=40, n_steps_per_fit=10, quiet=True)

    assert mismatching_rows(agent) == []
    assert agent.blocks[1]['grid']['batch'].action_history.shape == (10, 1)

    env = CountingEnv(horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=16, n_steps_per_fit=8, quiet=True)

    dataset = agent.blocks[1]['dataset']
    state, _, _, next_state, _, _ = agent.history_manager.parse_history(dataset)

    assert np.array_equal(next_state[0], np.array([[0., 7., 7.], [0., 8., 8.], [0., 9., 9.]]))
    assert np.array_equal(next_state[1], np.array([[0., 8., 8.], [0., 9., 9.], [0., 10., 10.]]))
    assert np.array_equal(state[1], next_state[0])

    env = CountingEnv(horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)

    core.learn(n_steps=16, n_steps_per_fit=8, quiet=True)

    dataset = agent.blocks[1]['dataset']
    state, _, _, next_state, _, _ = agent.history_manager.parse_history(dataset)
    nstep_state, _, _, nstep_next_state, _, _ = agent.history_manager.parse_nstep_history(
        dataset, gamma=0.99, n_steps_return=2)
    anchor, endpoint = _nstep_positions(agent.history_manager, dataset, gamma=0.99, n_steps_return=2)

    assert np.array_equal(anchor, np.array([0, 2, 3, 4, 5, 6]))
    assert np.array_equal(nstep_state[0], np.array([[0., 6., 6.], [0., 7., 7.], [0., 8., 8.]]))
    assert np.array_equal(nstep_state, state[anchor])
    assert np.array_equal(nstep_next_state, next_state[endpoint])


def test_attachment(tmpdir):
    env = CountingVecEnv(3, horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)
    core.learn(n_steps=81, n_steps_per_fit=27, quiet=True)

    block = agent.blocks[1]['dataset']
    window = block.history_state.windows('obs_history')

    converted = block.to_backend('torch')
    assert torch.equal(converted.history_state.positions, torch.tensor([0, 9, 18]))
    assert torch.equal(converted.history_state.windows('obs_history'), torch.from_numpy(window))

    assert len(block[1:].history_state) == 0

    both = block + agent.blocks[2]['dataset']
    assert np.array_equal(both.history_state.positions, np.array([0, 18, 36]))

    view = agent.blocks[1]['grid']['dataset'][np.array([0, 2])]
    rows, envs = np.nonzero(np.asarray(view.mask))
    order = np.argsort(envs * len(view.mask) + rows, kind='stable')
    assert np.array_equal(agent.history_manager.parse_state(view)[order],
                          agent.history_manager.parse_state(view.flatten()))

    path = tmpdir / 'block.msh'
    block.save(path)
    loaded = Dataset.load(path)
    assert np.array_equal(loaded.history_state.positions, block.history_state.positions)
    assert np.array_equal(loaded.history_state.windows('obs_history'), window)
    assert np.array_equal(agent.history_manager.parse_state(loaded), agent.blocks[1]['parse_state'])

    env = CountingEnv(horizon=10)
    agent = BlockRecordingAgent(env.info, history_length=3)
    core = Core(agent, env)
    core.learn(n_steps=16, n_steps_per_fit=8, quiet=True)

    first, second = agent.blocks[0]['dataset'], agent.blocks[1]['dataset']
    both = first + second

    assert len(second.history_state) == 1
    assert len(both.history_state) == 0
    assert np.array_equal(agent.history_manager.parse_state(both)[8], agent.blocks[1]['parse_state'][0])

    cases = ((CountingEnv(horizon=100), [6., 7., 8., 9., 10., 11.]),
             (CountingVecEnv(2, horizon=100), [3., 4., 5., 3., 4., 5.]))
    for env, steps in cases:
        agent = BlockRecordingAgent(env.info)
        core = Core(agent, env)

        core.learn(n_steps=12, n_steps_per_fit=6, quiet=True)
        converted = agent.blocks[1]['dataset'].to_backend('list')

        assert agent.history_manager.history_context() is None
        assert [len(block['dataset'].history_state) for block in agent.blocks] == [0, 0]
        assert [state[1] for state in converted.state] == steps
