import av
import numpy as np
import pytest
from pathlib import Path

from helper.dummies import DummyAgent, FrameRecorder, ZeroPolicy

from mushroom_rl.core import Core, Environment, Logger, MDPInfo, VectorizedEnvironment
from mushroom_rl.core.spaces import Box, Discrete
from mushroom_rl.environments import Atari

from mushroom_rl.policy import Policy


class RandomDiscretePolicy(Policy):
    def __init__(self, n):
        super().__init__('numpy')
        self._n = n

    def draw_action(self, state):
        return [np.random.randint(self._n)]


class DiscreteGreedyPolicy(Policy):
    def draw_action(self, state):
        return np.array([np.random.randint(4)])

    def draw_action_greedy(self, state):
        return np.array([1])


def test_greedy():
    from mushroom_rl.environments import GridWorld

    mdp = GridWorld.from_size(height=3, width=3, goal=(2, 2), start=(0, 0))
    core = Core(DummyAgent(mdp.info, DiscreteGreedyPolicy('numpy')), mdp)

    assert np.all(np.array(core.evaluate(n_steps=10, quiet=True, greedy=True).action) == 1)

    np.random.seed(0)
    assert not np.all(np.array(core.evaluate(n_steps=10, quiet=True).action) == 1)

    agent = DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n))
    with pytest.raises(NotImplementedError):
        Core(agent, mdp).evaluate(n_steps=5, quiet=True, greedy=True)


def test_atari_info():
    pytest.importorskip('ale_py')
    mdp = Atari(name='ALE/Breakout-v5', repeat_action_probability=0.0)
    core = Core(DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n)), mdp)

    np.random.seed(2)
    mdp.seed(2)
    core.learn(n_steps=100, n_steps_per_fit=1)
    dataset = core.evaluate(n_steps=20)

    assert {'lives', 'episode_frame_number', 'frame_number'} <= set(dataset.info)
    assert len(dataset) == 20
    assert np.array_equal(np.array(dataset.info['lives']), np.full(20, 5.))


class RenderingEnv(Environment):
    def __init__(self, horizon):
        observation_space = Box(0, 1, shape=(1,))
        action_space = Discrete(2)
        mdp_info = MDPInfo(observation_space, action_space, 0.99, horizon, dt=0.02, backend='numpy')

        self.render_flags = list()

        super().__init__(mdp_info)

    def reset(self, state=None):
        return np.zeros(1), {}

    def step(self, action):
        return np.zeros(1), 0.0, False, {}

    def render(self, record=False):
        self.render_flags.append(record)

        return np.full((2, 2, 3), len(self.render_flags), dtype=np.uint8) if record else None


def test_record():
    mdp = RenderingEnv(horizon=5)
    logger = Logger('test_core_record_evaluate', results_dir=None, recorder_class=FrameRecorder)
    core = Core(DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n)), mdp, logger=logger)

    assert core.agent.logger is logger

    core.evaluate(n_episodes=1, render=True, record=True, quiet=True)

    assert mdp.render_flags == [True] * 5
    assert len(logger.video_recorder.frames) == 5
    assert np.all(logger.video_recorder.frames[0] == 1)
    assert np.all(logger.video_recorder.frames[4] == 5)
    assert logger.video_recorder.fps == 50
    assert logger.video_recorder.n_stops == 1

    mdp = RenderingEnv(horizon=4)
    logger = Logger('test_core_record_learn', results_dir=None, recorder_class=FrameRecorder)
    agent = DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n))
    Core(agent, mdp, logger=logger).learn(n_steps=4, n_steps_per_fit=4, render=True, record=True, quiet=True)

    assert len(logger.video_recorder.frames) == 4
    assert logger.video_recorder.n_stops == 1


def test_record_errors():
    mdp = RenderingEnv(horizon=5)
    core = Core(DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n)), mdp)
    logger = Logger('test_core_record_without_render', results_dir=None, recorder_class=FrameRecorder)
    core_with_logger = Core(DummyAgent(mdp.info, RandomDiscretePolicy(mdp.info.action_space.n)), mdp, logger=logger)

    assert core.agent.logger is None

    for kwargs, c in [(dict(render=True, record=True), core), (dict(record=True), core_with_logger)]:
        with pytest.raises(AssertionError):
            c.evaluate(n_episodes=1, quiet=True, **kwargs)
        with pytest.raises(AssertionError):
            c.learn(n_steps=5, n_steps_per_fit=5, quiet=True, **kwargs)


class RenderingVecEnv(VectorizedEnvironment):
    def __init__(self, n_envs, horizon):
        observation_space = Box(0, 1, shape=(1,))
        action_space = Box(0, 1, shape=(1,))
        mdp_info = MDPInfo(observation_space, action_space, 0.99, horizon, dt=0.02, backend='numpy', n_envs=n_envs)

        self._steps = np.zeros(n_envs, dtype=int)

        super().__init__(mdp_info)

    def reset_all(self, env_mask, state=None):
        self._steps[env_mask] = 0

        return np.zeros((self.info.n_envs, 1)), {}

    def step_all(self, env_mask, action):
        self._steps[env_mask] += 1

        return (np.zeros((self.info.n_envs, 1)), np.zeros(self.info.n_envs), np.zeros(self.info.n_envs, dtype=bool),
                {})

    def render_all(self, env_mask, record=False):
        if not record:
            return None

        return np.stack([np.full((100, 100, 3), 10 * (self.info.n_envs * env + self._steps[env]), dtype=np.uint8)
                         for env in range(self.info.n_envs) if env_mask[env]])


def test_vectorized_record(tmpdir):
    mdp = RenderingVecEnv(n_envs=3, horizon=3)
    logger = Logger('test_vectorized_core_record', results_dir=tmpdir, fps=30)
    core = Core(DummyAgent(mdp.info, ZeroPolicy()), mdp, logger=logger)

    core.evaluate(n_episodes=3, render=True, record=True, quiet=True)

    video_dir = Path(tmpdir) / 'test_vectorized_core_record' / 'videos'
    videos = list(video_dir.rglob('*.mp4'))

    assert videos == [video_dir / 'recording.mp4']
    assert not list(video_dir.rglob('*.mkv'))
    assert logger.recorded_videos == videos
    assert videos[0].stat().st_size > 0

    with av.open(str(videos[0])) as container:
        values = [frame.to_ndarray(format='bgr24').mean() for frame in container.decode(video=0)]

    assert len(values) == 9
    assert all(value > 0 for value in values)


def test_vectorized_record_mask():
    mdp = RenderingVecEnv(n_envs=3, horizon=3)
    logger = Logger('test_vectorized_core_record_single', results_dir=None, recorder_class=FrameRecorder)
    core = Core(DummyAgent(mdp.info, ZeroPolicy()), mdp, logger=logger)

    core.evaluate(n_episodes=1, render=True, record=True, quiet=True)

    assert len(logger.video_recorder.frames) == 3
    assert all(frame.shape == (1, 100, 100, 3) for frame in logger.video_recorder.frames)
    assert all(np.all(mask == np.array([True, False, False])) for mask in logger.video_recorder.masks)
    assert logger.video_recorder.n_stops == 1

    mdp = RenderingVecEnv(n_envs=3, horizon=3)
    logger = Logger('test_vectorized_core_record_multi', results_dir=None, recorder_class=FrameRecorder)
    core = Core(DummyAgent(mdp.info, ZeroPolicy()), mdp, logger=logger)

    core.evaluate(n_episodes=2, render=True, record=True, quiet=True)

    assert len(logger.video_recorder.frames) == 3
    assert all(frame.shape == (2, 100, 100, 3) for frame in logger.video_recorder.frames)
    assert all(np.all(mask == np.array([True, True, False])) for mask in logger.video_recorder.masks)
    assert logger.video_recorder.n_stops == 1


def test_env_state_copy():
    from mushroom_rl.environments import (LQR, CartPole, InvertedPendulum, ShipSteering, PuddleWorld,
                                          Segway, CarOnHill)
    from mushroom_rl.environments.finite_mdp import FiniteMDP

    p = np.zeros((2, 2, 2))
    p[0, 0, 1] = 1.
    p[0, 1, 0] = 1.
    p[1, 0, 1] = 1.
    p[1, 1, 0] = 1.

    mdps = [LQR.generate(dimensions=2, max_pos=10., max_action=5., episodic=True), CartPole(),
            InvertedPendulum(), ShipSteering(), PuddleWorld(), Segway(), CarOnHill(),
            FiniteMDP(p, np.zeros((2, 2, 2)))]

    for mdp in mdps:
        state, _ = mdp.reset()
        internal = np.array(mdp._state, dtype=float, copy=True)
        np.asarray(state)[...] = np.asarray(state) + 100.
        assert np.allclose(np.array(mdp._state, dtype=float), internal)

        mdp.reset()
        next_state, _, _, _ = mdp.step(np.array([0]))
        internal = np.array(mdp._state, dtype=float, copy=True)
        np.asarray(next_state)[...] = np.asarray(next_state) + 100.
        assert np.allclose(np.array(mdp._state, dtype=float), internal)


class InfoEnv(Environment):
    def __init__(self):
        mdp_info = MDPInfo(Box(np.full((2,), -10.), np.full((2,), 10.), (2,)), Discrete(2), gamma=.99, horizon=10,
                           backend='numpy')
        self._t = 0
        self._episode = 0
        super().__init__(mdp_info)

    def reset(self, state=None):
        self._t = 0
        self._episode += 1
        return np.zeros(2), {'episode': float(self._episode)}

    def step(self, action):
        self._t += 1
        return np.full(2, float(self._t)), 1., self._t >= 4, {'t': float(self._t)}


class InfoVecEnv(VectorizedEnvironment):
    def __init__(self, n_envs=2, partial=False):
        mdp_info = MDPInfo(Box(np.full((2,), -10.), np.full((2,), 10.), (2,)), Discrete(2), gamma=.99, horizon=10,
                           backend='numpy', n_envs=n_envs)
        self._t = np.zeros(n_envs)
        self._episode = np.zeros(n_envs)
        self._partial = partial
        super().__init__(mdp_info)

    def reset_all(self, env_mask, state=None):
        self._t[env_mask] = 0.
        self._episode[env_mask] += 1.
        info = {'episode': self._episode.copy()}
        if self._partial:
            info['_episode'] = np.arange(self.info.n_envs) == 0
        return np.tile(self._t, (2, 1)).T.copy(), info

    def step_all(self, env_mask, action):
        self._t[env_mask] += 1
        absorbing = self._t >= 4
        info = {'t': self._t.copy()}
        if self._partial:
            info['_t'] = self._t % 2 == 1
        return np.tile(self._t, (2, 1)).T.copy(), np.ones(self.info.n_envs), absorbing & env_mask, info


def test_info():
    np.random.seed(42)
    agent = DummyAgent(InfoEnv().info, RandomDiscretePolicy(InfoEnv().info.action_space.n))
    Core(agent, InfoEnv()).learn(n_steps=8, n_steps_per_fit=4, quiet=True)

    seen = [np.asarray(dataset.info['t']) for dataset in agent.fits]
    assert len(seen) == 2
    assert np.array_equal(seen[0], np.array([1., 2., 3., 4.]))
    assert np.array_equal(seen[1], np.array([1., 2., 3., 4.]))

    np.random.seed(42)
    vec_agent = DummyAgent(InfoVecEnv().info, RandomDiscretePolicy(InfoVecEnv().info.action_space.n))
    Core(vec_agent, InfoVecEnv()).learn(n_steps=8, n_steps_per_fit=4, quiet=True)

    vec_seen = [np.asarray(dataset.info['t']) for dataset in vec_agent.fits]
    assert len(vec_seen) == 2
    assert np.array_equal(vec_seen[0], np.array([1., 2., 1., 2.]))
    assert np.array_equal(vec_seen[1], np.array([3., 4., 3., 4.]))

    np.random.seed(42)
    agent = DummyAgent(InfoEnv().info, RandomDiscretePolicy(InfoEnv().info.action_space.n))
    dataset = Core(agent, InfoEnv()).evaluate(n_episodes=3, quiet=True)

    assert np.array_equal(dataset.episode_info['episode'], np.array([1., 2., 3.]))
    assert dataset[2:6].episode_info == {}
    assert np.array_equal(np.asarray(dataset[2:6].info['t']), np.array([3., 4., 1., 2.]))

    np.random.seed(42)
    vec_agent = DummyAgent(InfoVecEnv().info, RandomDiscretePolicy(InfoVecEnv().info.action_space.n))
    vec_dataset = Core(vec_agent, InfoVecEnv()).evaluate(n_steps=8, quiet=True)

    assert np.array_equal(vec_dataset.episode_info['episode'], np.array([1., 1.]))
    assert np.array_equal(np.asarray(vec_dataset.flatten().info['t']), np.array([1., 2., 3., 4., 1., 2., 3., 4.]))
    assert vec_dataset.info.mask == {} and vec_dataset.episode_info.mask == {}

    np.random.seed(42)
    vec_agent = DummyAgent(InfoVecEnv().info, RandomDiscretePolicy(InfoVecEnv().info.action_space.n))
    flat = Core(vec_agent, InfoVecEnv(partial=True)).evaluate(n_steps=8, quiet=True).flatten()

    assert set(flat.info) == {'t'} and set(flat.episode_info) == {'episode'}
    assert np.array_equal(flat.info.mask['t'], np.array([True, False, True, False] * 2))
    assert np.array_equal(flat.info['t'][flat.info.mask['t']], np.array([1., 3., 1., 3.]))
    assert np.array_equal(flat.episode_info.mask['episode'], np.array([True, False]))
    assert flat.episode_info['episode'][0] == 1.
