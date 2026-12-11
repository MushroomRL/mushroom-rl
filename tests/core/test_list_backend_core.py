import numpy as np
import pytest

from helper.dummies import DummyAgent

from mushroom_rl.core import Agent, AgentInfo, Core, Dataset, Environment, VectorizedEnvironment, EnvInfo, Box
from mushroom_rl.core.history_manager import HistoryManager
from mushroom_rl.environments import Gymnasium
from mushroom_rl.policy import Policy
from mushroom_rl.rl_utils.preprocessors import Preprocessor

from mushroom_rl.core._impl.history_state import HistoryState


def dummy_agent(env_info, action_fn):
    agent = Agent(env_info, Policy('numpy'))
    agent.draw_action = action_fn
    agent.fit = lambda dataset: None
    return agent


class CountingListPreprocessor(Preprocessor):
    def __init__(self):
        self.batch_sizes = list()
        self._offset = 0
        super().__init__()

    def __call__(self, obs):
        return [o + self._offset for o in obs]

    def update(self, obs):
        self.batch_sizes.append(len(obs))
        self._offset += 1


class ListStepRecorder(object):
    def __init__(self):
        self.states = list()
        self.next_states = list()
        self.lasts = list()

    def __call__(self, samples):
        state, _, _, next_state, _, last = samples[:6]
        self.states.append(np.array(state))
        self.next_states.append(np.array(next_state))
        self.lasts.append(np.array(last))


class VariableLengthEnv(Environment):
    def __init__(self):
        env_info = EnvInfo(Box(-np.inf, np.inf, shape=(1,)), Box(-1.0, 1.0, shape=(1,)),
                           gamma=0.9, horizon=5, backend='list')
        self._t = 0
        super().__init__(env_info)

    def reset(self, state=None):
        self._t = 0
        return [0.0], {'v': 0}

    def step(self, action):
        self._t += 1
        absorbing = self._t >= 4
        return [float(i) for i in range(self._t + 1)], 1.0, absorbing, {'v': self._t}

    def render(self, record=False):
        pass

    def stop(self):
        pass


class ObjectEnv(Environment):
    def __init__(self):
        env_info = EnvInfo(Box(-np.inf, np.inf, shape=(1,)), Box(-1.0, 1.0, shape=(1,)),
                           gamma=0.9, horizon=5, backend='list')
        self._t = 0
        super().__init__(env_info)

    def reset(self, state=None):
        self._t = 0
        return {'id': 0}, {}

    def step(self, action):
        self._t += 1
        absorbing = self._t >= 3
        return {'id': self._t}, 1.0, absorbing, {}

    def render(self, record=False):
        pass

    def stop(self):
        pass


class ListVecEnv(VectorizedEnvironment):
    def __init__(self, with_info=True, ragged=False):
        n_envs = 3
        env_info = EnvInfo(Box(-np.inf, np.inf, shape=(2,)), Box(-1.0, 1.0, shape=(1,)),
                           gamma=0.9, horizon=10, backend='list', n_envs=n_envs)
        self._with_info = with_info
        self._ragged = ragged
        self._t = np.zeros(n_envs, dtype=int)
        super().__init__(env_info)

    def reset_all(self, env_mask, state=None):
        self._t[np.asarray(env_mask)] = 0
        return self._obs(), self._step_info()

    def step_all(self, env_mask, action):
        self._t[np.asarray(env_mask)] += 1
        reward = np.ones(self.info.n_envs)
        absorbing = (self._t >= 4) & np.asarray(env_mask)
        return self._obs(), reward, absorbing, self._step_info()

    def render_all(self, env_mask, record=False):
        pass

    def stop(self):
        pass

    def _obs(self):
        if self._ragged:
            return [np.zeros(1 + t + e) for e, t in enumerate(self._t)]
        return [np.array([float(t), float(t)]) for t in self._t]

    def _step_info(self):
        return {'v': [float(t) for t in self._t]} if self._with_info else {}


class StaggeredListVecEnv(VectorizedEnvironment):
    def __init__(self):
        n_envs = 3
        env_info = EnvInfo(Box(-np.inf, np.inf, shape=(2,)), Box(-1.0, 1.0, shape=(1,)),
                           gamma=0.9, horizon=10, backend='list', n_envs=n_envs)
        self._episode_lengths = np.array([2, 3, 5])
        self._t = np.zeros(n_envs, dtype=int)
        super().__init__(env_info)

    def reset_all(self, env_mask, state=None):
        self._t[np.asarray(env_mask)] = 0
        return self._obs(), {}

    def step_all(self, env_mask, action):
        self._t[np.asarray(env_mask)] += 1
        reward = np.ones(self.info.n_envs)
        absorbing = (self._t >= self._episode_lengths) & np.asarray(env_mask)
        return self._obs(), reward, absorbing, {}

    def render_all(self, env_mask, record=False):
        pass

    def stop(self):
        pass

    def _obs(self):
        return [np.array([float(t), float(t)]) for t in self._t]


def test_ragged_states():
    env = VariableLengthEnv()
    agent = dummy_agent(env.info, lambda state: list(range(len(state))))
    core = Core(agent, env)

    dataset = core.evaluate(n_episodes=2, quiet=True)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_episodes == 2
    assert len(dataset) == 8
    assert dataset.state[0] == [0.0]
    assert dataset.state[3] == [0.0, 1.0, 2.0, 3.0]
    assert dataset.action[0] == [0]
    assert dataset.action[3] == [0, 1, 2, 3]
    assert dataset.info['v'] == [1, 2, 3, 4, 1, 2, 3, 4]
    assert dataset[:4].info['v'] == [1, 2, 3, 4]
    assert np.array_equal(dataset.compute_J(), np.array([4.0, 4.0]))

    vec_env = ListVecEnv(with_info=False, ragged=True)
    vec_core = Core(dummy_agent(vec_env.info, lambda state: [np.array([0.0]) for _ in state]), vec_env)

    assert [len(x) for x in vec_core.evaluate(n_episodes=3, quiet=True).get_init_states()] == [1, 2, 3]


def test_object_states():
    env = ObjectEnv()
    agent = dummy_agent(env.info, lambda state: {'move': state['id']})
    core = Core(agent, env)

    dataset = core.evaluate(n_episodes=1, quiet=True)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_episodes == 1
    assert len(dataset) == 3
    assert dataset.state[0] == {'id': 0}
    assert dataset.state[2] == {'id': 2}
    assert dataset.action[0] == {'move': 0}
    assert dataset.action[2] == {'move': 2}
    assert dataset[:2].state[1] == {'id': 1}
    assert list(dataset.info.keys()) == []


def test_vectorized_info():
    env = ListVecEnv(with_info=True)
    core = Core(dummy_agent(env.info, lambda state: [np.array([0.0]) for _ in state]), env)

    dataset = core.evaluate(n_steps=30, quiet=True)
    empty = core.evaluate(n_steps=0, quiet=True)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_steps == 30
    assert dataset.flatten().info['v'] == [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0,
                                           1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0,
                                           1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0]
    assert np.array_equal(dataset.compute_J(), np.array([4., 4., 4., 4., 4., 4.]))
    assert empty.n_steps == 0
    assert empty.n_episodes == 0
    assert empty.backend.get_backend_name() == 'list'
    assert empty.compute_metrics() == dict(n_episodes=0)
    assert len(empty.get_init_states()) == 0 and len(empty.episodes_length) == 0
    assert empty.mask.shape == empty.to_backend('numpy').mask.shape == (0, 3)

    core.learn(n_steps=40, n_steps_per_fit=7, quiet=True)
    core.learn(n_episodes=6, n_episodes_per_fit=2, quiet=True)

    env = ListVecEnv(with_info=False)
    core = Core(dummy_agent(env.info, lambda state: [np.array([0.0]) for _ in state]), env)
    dataset = core.evaluate(n_steps=30, quiet=True)

    assert dataset.n_steps == 30
    assert list(dataset.info.keys()) == []


def test_reset_preprocessing():
    np.random.seed(42)

    env = StaggeredListVecEnv()
    agent = dummy_agent(env.info, lambda state: [np.array([0.0]) for _ in state])
    preprocessor = CountingListPreprocessor()
    agent.add_core_preprocessor(preprocessor)

    recorder = ListStepRecorder()
    core = Core(agent, env, callback_step=recorder)

    core.evaluate(n_steps=90, quiet=True)

    assert sum(preprocessor.batch_sizes) == 121
    assert min(preprocessor.batch_sizes) > 0

    for t in range(1, len(recorder.states)):
        for e in range(env.info.n_envs):
            if not recorder.lasts[t - 1][e]:
                assert np.array_equal(recorder.next_states[t - 1][e], recorder.states[t][e])


def test_infinite_horizon():
    pytest.importorskip('gymnasium')
    env = Gymnasium(name='MountainCar-v0', horizon=np.inf, gamma=1.)
    env.seed(1)

    agent = dummy_agent(env.info, lambda state: np.array([2 if state[1] >= 0 else 0]))
    core = Core(agent, env)

    dataset = core.evaluate(n_episodes=2, quiet=True)

    assert dataset.backend.get_backend_name() == 'list'
    assert dataset.n_episodes == 2
    assert np.array_equal(dataset.compute_J(), np.array([-124., -122.]))


class ListActionPolicy(Policy):
    def draw_action(self, state, **kwargs):
        return [np.array([float(s[0])]) for s in state]


def test_learn_through_resets():
    env = ListVecEnv(with_info=False)
    agent = DummyAgent(env.info, ListActionPolicy('numpy'), backend='list')
    core = Core(agent, env)

    core.learn(n_steps=30, n_steps_per_fit=6, quiet=True)

    fit_actions = [[float(a[0]) for a in dataset.action] for dataset in agent.fits]
    assert fit_actions == [[0., 1., 0., 1., 0., 1.], [2., 3., 2., 3., 2., 3.], [0., 1., 0., 1., 0., 1.],
                           [2., 3., 2., 3., 2., 3.], [0., 1., 0., 1., 0., 1.]]


def test_unsupported():
    env = ListVecEnv(with_info=False)
    agent = DummyAgent(env.info, ListActionPolicy('numpy'), backend='list')
    list_dataset = Dataset.from_array([[0.], [1.]], [[0.], [0.]], [1., 1.], [[1.], [2.]], [False, False],
                                      [False, True], gamma=0.9, backend='list')

    states = np.array([[0.], [1.]])
    actions = np.array([[0.], [0.]])
    rewards = np.array([1., 1.])
    absorbings = np.array([False, False])
    lasts = np.array([False, True])
    stateful = Dataset.from_array(states, actions, rewards, states + 1, absorbings, lasts,
                                  policy_state=np.zeros((2, 1)), policy_next_state=np.zeros((2, 1)), gamma=0.9)
    with_history = Dataset.from_array(states, actions, rewards, states + 1, absorbings, lasts, gamma=0.9)
    with_history._history_state = HistoryState('numpy', None, np.array([0]), {'obs_history': np.array([[1.]])})
    plain = Dataset.from_array(states, actions, rewards, states + 1, absorbings, lasts, gamma=0.9)

    with pytest.raises(NotImplementedError):
        DummyAgent(env.info, ListActionPolicy('numpy'), backend='list', history_length=2)
    with pytest.raises(NotImplementedError):
        agent.history_manager.parse_nstep_history(list_dataset, gamma=0.9, n_steps_return=1)
    with pytest.raises(NotImplementedError):
        agent.history_manager.parse_history(list_dataset, anchor_idxs=[1])
    with pytest.raises(NotImplementedError):
        stateful.to_backend('list')
    with pytest.raises(NotImplementedError):
        with_history.to_backend('list')
    assert plain.to_backend('list').state == [[0.], [1.]]


def test_reset_last_action():
    env_info = EnvInfo(Box(-1., 1., shape=(1,)), Box(-1., 1., shape=(1,)), 0.99, 10)
    history_manager = HistoryManager(env_info, AgentInfo(is_episodic=False, policy_state_shape=None, backend='list'))
    action = [{'move': 0}, {'move': 1}, {'move': 2}]

    history_manager.reset_vectorized(np.array([True, True, True]))
    history_manager.record_action(action)
    history_manager.reset_vectorized(np.array([False, True, False]))

    assert history_manager._last_action == [{'move': 0}, None, {'move': 2}]
    assert action == [{'move': 0}, {'move': 1}, {'move': 2}]
