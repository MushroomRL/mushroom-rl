from copy import deepcopy

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import optim

from helper.cases import devices

from mushroom_rl.algorithms.actor_critic import PPO
from mushroom_rl.algorithms.value import DQN
from mushroom_rl.approximators.parametric.networks import ActorNetwork, FeedForwardNetwork, QNetwork
from mushroom_rl.core import Agent, Core, EnvInfo
from mushroom_rl.core.spaces import Box
from mushroom_rl.environments import Gymnasium, InvertedPendulum
from mushroom_rl.policy import EpsGreedy, GaussianTorchPolicy
from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.rl_utils.preprocessors import MinMaxPreprocessor, StandardizationPreprocessor
from mushroom_rl.rl_utils.replay_memory import ReplayMemory


def test_minmax_save(tmpdir):
    pytest.importorskip('gymnasium')
    np.random.seed(42)
    torch.manual_seed(42)

    env = Gymnasium('CartPole-v1', horizon=500, gamma=.99)
    env.seed(42)

    epsilon_random = Parameter(value=1.)
    pi = EpsGreedy(epsilon=epsilon_random, backend='torch')

    input_shape = env.info.observation_space.shape

    approximator_params = dict(network=QNetwork,
                               optimizer={'class':  optim.Adam,
                                          'params': {'lr': .001}},
                               loss=F.smooth_l1_loss,
                               input_shape=input_shape,
                               output_shape=env.info.action_space.size,
                               n_actions=env.info.action_space.n,
                               n_features=None
                               )

    alg_params = dict(batch_size=5, replay_memory=ReplayMemory(10, 500), target_update_frequency=50)

    agent = DQN(env.info, pi, approximator_params=approximator_params, **alg_params)

    norm_box = MinMaxPreprocessor(env_info=env.info, clip_obs=5.0, alpha=0.001)
    agent.add_core_preprocessor(norm_box)

    core = Core(agent, env)

    core.learn(n_steps=100, n_steps_per_fit=1, quiet=True)
    dataset = core.evaluate(n_steps=1000)

    assert (dataset.state.min() >= -norm_box._clip_obs and dataset.state.max() <= norm_box._clip_obs)

    state_dict1 = deepcopy(norm_box.__dict__)

    norm_box.save(tmpdir / 'norm_box.msh')
    agent.save(tmpdir / 'agent.msh')

    core.learn(n_steps=100, n_steps_per_fit=1, quiet=True)

    norm_box_new = MinMaxPreprocessor.load(tmpdir / 'norm_box.msh')

    agent_new = DQN.load(tmpdir / 'agent.msh')

    assert len(agent_new.core_preprocessors) == 1

    norm_box_agent = agent_new.core_preprocessors[0]

    state_dict2 = norm_box_new.__dict__
    state_dict3 = norm_box_agent.__dict__

    assert (state_dict1["_obs_runstand"].mean == state_dict2["_obs_runstand"].mean).all() \
           and (state_dict1["_obs_runstand"].std == state_dict2["_obs_runstand"].std).all()

    assert (state_dict1["_obs_runstand"].mean == state_dict3["_obs_runstand"].mean).all() \
           and (state_dict1["_obs_runstand"].std == state_dict3["_obs_runstand"].std).all()


def test_minmax_backend():
    pytest.importorskip('gymnasium')
    np.random.seed(42)

    env = Gymnasium('CartPole-v1', horizon=500, gamma=.99)

    env_info_torch = EnvInfo(env.info.observation_space, env.info.action_space, env.info.gamma, env.info.horizon,
                             env.info.dt, backend='torch')

    norm_box_np = MinMaxPreprocessor(env_info=env.info, clip_obs=5.0, alpha=0.001)
    norm_box_torch = MinMaxPreprocessor(env_info=env_info_torch, clip_obs=5.0, alpha=0.001)

    env.seed(42)
    env.reset()
    for i in range(20):
        action = np.random.randint(1, size=env.info.action_space.shape)
        next_state, _, absorbing, _ = env.step(action)

        next_state_np = norm_box_np(next_state)
        next_state_torch = norm_box_torch(torch.from_numpy(next_state)).detach().cpu().numpy()

        assert np.allclose(next_state_np, next_state_torch, rtol=1e-4)

        norm_box_np.update(next_state)
        norm_box_torch.update(torch.from_numpy(next_state))

        if absorbing:
            env.reset()


def test_minmax():
    bounded = EnvInfo(Box(np.zeros(3), 2 * np.ones(3)), Box(-np.ones(1), np.ones(1)), .99, 100)
    partly_unbounded = EnvInfo(Box(np.array([0., -np.inf, 0.]), np.array([2., np.inf, 2.])),
                               Box(-np.ones(1), np.ones(1)), .99, 100)

    for env_info in (bounded, partly_unbounded):
        preprocessor = MinMaxPreprocessor(env_info=env_info)
        obs = np.array([[0.5, 1.5, 0.25]])
        original = obs.copy()

        normalized = preprocessor(obs)

        assert np.array_equal(obs, original)
        assert not np.array_equal(normalized, original)

    env_info = EnvInfo(Box(np.zeros((2, 2)), 2 * np.ones((2, 2))), Box(-np.ones(1), np.ones(1)), .99, 100)
    preprocessor = MinMaxPreprocessor(env_info=env_info)

    assert preprocessor._obs_mask.shape == (2, 2)
    assert not preprocessor._run_norm_obs

    normalized = preprocessor(np.array([[[0., 1.], [2., 0.5]]]))

    assert np.allclose(normalized, np.array([[[-1., 0.], [1., -0.5]]]))

    low = np.array([-np.inf, 0., -np.inf])
    high = np.array([np.inf, 4., np.inf])
    env_info = EnvInfo(Box(low, high), Box(-np.ones(1), np.ones(1)), .99, 100)
    preprocessor = MinMaxPreprocessor(env_info=env_info)

    assert preprocessor._run_norm_obs
    assert preprocessor._obs_mask.sum() == 1

    normalized = preprocessor(np.array([[1., 1., 1.]]))

    assert np.isclose(normalized[0, 1], -0.5)


def test_agent_preprocessor_history(tmpdir):
    np.random.seed(1)
    torch.manual_seed(1)

    env = InvertedPendulum(horizon=50)
    history_length = 4
    window_shape = (history_length,) + env.info.observation_space.shape

    critic_params = dict(network=FeedForwardNetwork,
                         optimizer={'class': optim.Adam, 'params': {'lr': 3e-4}},
                         loss=F.mse_loss, n_features=None, n_layers=0,
                         input_shape=window_shape, output_shape=())

    policy = GaussianTorchPolicy(ActorNetwork, window_shape, env.info.action_space.shape,
                                 std_0=1., n_features=None, n_layers=0)

    agent = PPO(env.info, policy, actor_optimizer={'class': optim.Adam, 'params': {'lr': 3e-4}},
                n_epochs_policy=2, batch_size=32, eps_ppo=.2, lam=.95,
                critic_params=critic_params, history_length=history_length)

    preprocessor = StandardizationPreprocessor(env.info, backend='torch')
    agent.add_agent_preprocessor(preprocessor)

    core = Core(agent, env)
    core.learn(n_episodes=2, n_episodes_per_fit=1, quiet=True)

    assert preprocessor._obs_runstand.mean.shape == env.info.observation_space.shape
    assert preprocessor._obs_runstand.std.shape == env.info.observation_space.shape
    assert preprocessor._obs_runstand._n == 101

    dataset = core.evaluate(n_episodes=1, quiet=True)
    assert len(dataset) == 50

    agent.save(tmpdir / 'agent_history_preprocessor.msh')
    agent_new = Agent.load(tmpdir / 'agent_history_preprocessor.msh')

    assert len(agent_new.history_manager.preprocessors) == 1
    loaded = agent_new.history_manager.preprocessors[0]
    assert np.allclose(loaded._obs_runstand.mean, preprocessor._obs_runstand.mean)
    assert np.allclose(loaded._obs_runstand.std, preprocessor._obs_runstand.std)

    agent_new.add_agent_preprocessor(StandardizationPreprocessor(env.info, backend='torch'))
    assert len(agent_new.history_manager.preprocessors) == 2


def test_standardization_shape():
    env_info = EnvInfo(Box(-np.ones((3, 1)), np.ones((3, 1))), Box(-np.ones(1), np.ones(1)), .99, 100)
    preprocessor = StandardizationPreprocessor(env_info=env_info)
    preprocessor.update(np.array([[1.], [2.], [3.]]))
    preprocessor.update(np.array([[3.], [2.], [1.]]))

    normalized = preprocessor(np.array([[1.], [2.], [3.]]))

    assert normalized.shape == (3, 1)
    assert np.allclose(normalized, [[-0.24253563], [0.60302269], [1.21267813]])


@pytest.mark.parametrize('device', devices())
def test_device(device):
    env_info = EnvInfo(Box(np.zeros(3), 2 * np.ones(3)), Box(-np.ones(1), np.ones(1)), .99, 100)
    obs = torch.ones(1, 3, device=device)

    standardization = StandardizationPreprocessor(env_info, backend='torch', device=device)
    standardization.update(obs)
    min_max = MinMaxPreprocessor(env_info, backend='torch', device=device)

    assert standardization._obs_runstand.mean.device.type == device
    assert standardization(obs).device.type == device
    assert min_max._obs_mask.device.type == device
    assert min_max._obs_mean.device.type == device
    assert min_max._obs_delta.device.type == device
    assert min_max(obs).device.type == device

    env_info = EnvInfo(Box(np.zeros(3), 2 * np.ones(3)), Box(-np.ones(1), np.ones(1)), .99, 100,
                       backend='torch', device=device)
    preprocessor = MinMaxPreprocessor(env_info=env_info)

    assert preprocessor._obs_runstand.mean.device.type == device
    assert preprocessor._obs_mean.device.type == device
    assert preprocessor(torch.ones(1, 3, device=device)).device.type == device

    env_info = EnvInfo(Box(np.zeros(3), 2 * np.ones(3)), Box(-np.ones(1), np.ones(1)), .99, 100,
                       backend='torch', device='cpu')
    obs = torch.tensor([[0.5, 1., 1.5]])

    standardization = StandardizationPreprocessor(env_info)
    standardization.update(obs)
    min_max = MinMaxPreprocessor(env_info)
    expected = standardization(obs), min_max(obs)

    assert standardization.to(device) is standardization
    assert min_max.to(device) is min_max
    assert standardization.device == device
    assert standardization._obs_runstand.mean.device.type == device
    assert min_max.device == device
    assert min_max._obs_runstand.mean.device.type == device
    assert min_max._obs_mask.device.type == device
    assert min_max._obs_mean.device.type == device
    assert min_max._obs_delta.device.type == device
    assert torch.allclose(standardization(obs.to(device)).cpu(), expected[0])
    assert torch.allclose(min_max(obs.to(device)).cpu(), expected[1])
