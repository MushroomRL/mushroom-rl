from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torch.optim as optim

from helper.cases import devices
from helper.dummies import PointVecEnv
from helper.utils import TestUtils as tu

from mushroom_rl.core import Batch, Core
from mushroom_rl.core.asymmetric_history_manager import AsymmetricHistoryManager
from mushroom_rl.core.dataset_info import DatasetInfo
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.algorithms.actor_critic.deep_actor_critic import PPO_BPTT, RudinPPO
from mushroom_rl.environments import InvertedPendulum, LQR
from mushroom_rl.policy import GaussianTorchPolicy, RecurrentGaussianTorchPolicy
from mushroom_rl.approximators.parametric.networks import (
    FeedForwardNetwork, ActorNetwork, RecurrentActorNetwork, RecurrentCriticNetwork
)


def learn(alg, policy, alg_params, mdp, n_steps=50, asymmetric=None, n_steps_per_fit=None):
    make = alg if asymmetric is None else partial(alg.asymmetric, **asymmetric)
    agent = make(mdp.info, policy, **alg_params)
    core = Core(agent, mdp)
    core.learn(n_steps=n_steps, n_steps_per_fit=n_steps_per_fit or n_steps)
    return agent


def make_bptt_setup(use_prev_action=False, rnn_type='gru', num_hidden_layers=1, action_history_length=1,
                    input_shape=(2,)):
    n_features, n_hidden = 4, 4
    dim_env_state, dim_action = 2, 1  # InvertedPendulum
    window_shape = (dim_action,) if action_history_length == 1 else (action_history_length, dim_action)

    policy = RecurrentGaussianTorchPolicy(
        network=RecurrentActorNetwork,
        input_shape=input_shape,
        output_shape=(dim_action,),
        n_features=n_features,
        n_hidden_features=n_hidden,
        rnn_type=rnn_type,
        num_hidden_layers=num_hidden_layers,
        action_history_shape=window_shape if use_prev_action else None,
    )

    alg_params = dict(
        actor_optimizer={'class': optim.Adam, 'params': {'lr': 3e-4}},
        critic_params=dict(
            network=RecurrentCriticNetwork,
            optimizer={'class': optim.Adam, 'params': {'lr': 3e-4}},
            loss=F.mse_loss,
            input_shape=(dim_env_state,),
            output_shape=(),
            n_features=n_features,
            n_hidden_features=n_hidden,
            rnn_type=rnn_type,
            num_hidden_layers=num_hidden_layers,
            action_history_shape=window_shape if use_prev_action else None,
        ),
        n_epochs_policy=2, batch_size=64, eps_ppo=.2, lam=.95,
        dim_env_state=dim_env_state,
        action_history_length=action_history_length if use_prev_action else 0,
    )

    return policy, alg_params


def make_rudin_setup(desired_kl=0.01, input_shape=(2,)):
    policy = GaussianTorchPolicy(
        ActorNetwork,
        input_shape,
        (1,),
        std_0=1., n_features=None, n_layers=0,
    )

    alg_params = dict(
        actor_optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True},
                         'clipping': {'method': torch.nn.utils.clip_grad_norm_, 'params': {'max_norm': 1.}}},
        critic_params=dict(
            network=FeedForwardNetwork,
            optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True}},
            loss=F.mse_loss,
            n_features=None, n_layers=0,
            input_shape=(2,), output_shape=(),
        ),
        n_epochs_policy=4, batch_size=64, eps_ppo=.2, lam=.95,
        schedule='adaptive', desired_kl=desired_kl,
    )

    return policy, alg_params


def make_rudin_history_setup(history_length):
    dim_env_state, dim_action = 2, 1  # InvertedPendulum
    window_shape = (history_length, dim_env_state)

    policy = GaussianTorchPolicy(
        ActorNetwork,
        window_shape,
        (dim_action,),
        std_0=1., n_features=None, n_layers=0,
    )

    alg_params = dict(
        actor_optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True},
                         'clipping': {'method': torch.nn.utils.clip_grad_norm_, 'params': {'max_norm': 1.}}},
        critic_params=dict(
            network=FeedForwardNetwork,
            optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True}},
            loss=F.mse_loss,
            input_shape=window_shape, output_shape=(),
            n_features=None, n_layers=0,
        ),
        n_epochs_policy=4, batch_size=64, eps_ppo=.2, lam=.95,
        schedule='adaptive', desired_kl=0.01,
        history_length=history_length,
    )

    return policy, alg_params


def make_rudin_action_history_setup(action_history_length):
    dim_env_state, dim_action = 2, 1  # InvertedPendulum
    action_history_shape = (dim_action,)

    policy = GaussianTorchPolicy(
        ActorNetwork,
        (dim_env_state,),
        (dim_action,),
        std_0=1., n_features=None, n_layers=0,
        action_history_shape=action_history_shape,
    )

    alg_params = dict(
        actor_optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True},
                         'clipping': {'method': torch.nn.utils.clip_grad_norm_, 'params': {'max_norm': 1.}}},
        critic_params=dict(
            network=FeedForwardNetwork,
            optimizer={'class': optim.Adam, 'params': {'lr': 3e-4, 'fused': True}},
            loss=F.mse_loss,
            n_features=None, n_layers=0,
            input_shape=(dim_env_state,), output_shape=(),
            action_history_shape=action_history_shape,
        ),
        n_epochs_policy=4, batch_size=64, eps_ppo=.2, lam=.95,
        schedule='adaptive', desired_kl=0.01,
        action_history_length=action_history_length,
    )

    return policy, alg_params


@pytest.mark.parametrize('device', devices())
def test_PPO_BPTT(device, tmpdir):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup()

    agent = learn(PPO_BPTT, policy, alg_params, LQR.generate(s_dim=2, a_dim=1, horizon=50))
    w = agent.policy.get_weights()

    tu.assert_recorded(w, 'test_PPO_BPTT', device)

    tu.assert_save_load(agent, tmpdir / 'agent.msh')


@pytest.mark.parametrize('device', devices())
def test_PPO_BPTT_prev_action(device):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup(use_prev_action=True)

    w = learn(PPO_BPTT, policy, alg_params, LQR.generate(s_dim=2, a_dim=1, horizon=50)).policy.get_weights()

    tu.assert_recorded(w, 'test_PPO_BPTT_prev_action', device)


@pytest.mark.parametrize('device', devices())
def test_PPO_BPTT_action_history_length(device):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup(use_prev_action=True, action_history_length=2)

    w = learn(PPO_BPTT, policy, alg_params, LQR.generate(s_dim=2, a_dim=1, horizon=50)).policy.get_weights()

    tu.assert_recorded(w, 'test_PPO_BPTT_action_history_length', device)


@pytest.mark.parametrize('device', devices())
def test_RudinPPO(device, tmpdir):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)

    agent = learn(RudinPPO, *make_rudin_setup(), InvertedPendulum(horizon=50))
    w = agent.policy.get_weights()
    tu.assert_recorded(w, 'test_RudinPPO_0', device)

    tu.assert_save_load(agent, tmpdir / 'agent.msh')

    w = learn(RudinPPO, *make_rudin_setup(2e-4), InvertedPendulum(horizon=50), n_steps=150).policy.get_weights()
    tu.assert_recorded(w, 'test_RudinPPO_1', device)

    policy, alg_params = make_rudin_setup()
    alg_params['critic_params']['optimizer'] = {'class': optim.Adam, 'params': {'lr': 3e-4}}
    with pytest.raises(AssertionError, match='capturable=True or fused=True'):
        RudinPPO(InvertedPendulum(horizon=50).info, policy, **alg_params)
    alg_params['schedule'] = 'fixed'
    assert RudinPPO(InvertedPendulum(horizon=50).info, policy, **alg_params)._actor_learning_rate == 3e-4


@pytest.mark.parametrize('device', devices())
def test_RudinPPO_history_length(device):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_rudin_history_setup(history_length=3)

    agent = learn(RudinPPO, policy, alg_params, InvertedPendulum(horizon=50))
    w = agent.policy.get_weights()

    assert agent.history_length == 3
    tu.assert_recorded(w, 'test_RudinPPO_history_length', device)


@pytest.mark.parametrize('device', devices())
def test_RudinPPO_action_history_length(device):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_rudin_action_history_setup(action_history_length=1)

    agent = learn(RudinPPO, policy, alg_params, InvertedPendulum(horizon=50))
    w = agent.policy.get_weights()

    assert agent._history_manager.uses_action
    tu.assert_recorded(w, 'test_RudinPPO_action_history_length', device)


@pytest.mark.parametrize('device', devices())
def test_asymmetric(device, tmpdir):
    np.random.seed(1)
    torch.manual_seed(1)
    asymmetric = dict(actor_indices=[1], critic_indices=[1, 0], critic_history_length=2)
    policy, alg_params = make_rudin_setup(input_shape=(1,))
    alg_params['critic_params']['input_shape'] = (2, 2)
    agent = learn(RudinPPO, policy, alg_params, InvertedPendulum(horizon=50), asymmetric=asymmetric)

    tu.assert_recorded(agent.policy.get_weights(), 'test_asymmetric_RudinPPO', device)
    assert type(agent.history_manager) is AsymmetricHistoryManager
    tu.assert_save_load(agent, tmpdir / 'rudin.msh')

    policy, alg_params = make_bptt_setup(input_shape=(1,))
    mdp = LQR.generate(s_dim=2, a_dim=1, horizon=50)
    agent = learn(PPO_BPTT, policy, alg_params, mdp, asymmetric=dict(actor_indices=[1], critic_indices=[1, 0]))
    tu.assert_recorded(agent.policy.get_weights(), 'test_asymmetric_PPO_BPTT', device)
    dataset = Core(agent, mdp).evaluate(n_steps=20, quiet=True)
    batch = agent.history_manager.parse_history(dataset, get_policy_state=True)
    sequences, _ = agent._transform_to_sequences(batch, batch.state)

    assert type(agent.history_manager) is AsymmetricHistoryManager
    assert sequences.state.shape[-1] == 1 and sequences.critic_state.shape[-1] == 2
    assert torch.equal(sequences.critic_state[:, 0, 0], sequences.state[:, 0, 0])
    tu.assert_save_load(agent, tmpdir / 'bptt.msh')


@pytest.mark.parametrize('device', devices())
def test_vectorized(device):
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)

    for alg, (policy, alg_params) in ((RudinPPO, make_rudin_setup()), (PPO_BPTT, make_bptt_setup())):
        agent = learn(alg, policy, alg_params, PointVecEnv(4, device), n_steps=210, n_steps_per_fit=70)
        tu.assert_recorded(agent.policy.get_weights(), f'test_vectorized_{alg.__name__}', device)


def test_PPO_BPTT_lstm():
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup(rnn_type='lstm')

    agent = learn(PPO_BPTT, policy, alg_params, LQR.generate(s_dim=2, a_dim=1, horizon=50))

    assert agent.policy.policy_state_shape == (2, 1, 4)
    assert torch.all(torch.isfinite(agent.policy.get_weights()))


def test_PPO_BPTT_multi_layer():
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup(num_hidden_layers=2)

    agent = learn(PPO_BPTT, policy, alg_params, LQR.generate(s_dim=2, a_dim=1, horizon=50))

    assert agent.policy.policy_state_shape == (2, 4)
    assert torch.all(torch.isfinite(agent.policy.get_weights()))


def test_PPO_BPTT_sequence_cut():
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    policy, alg_params = make_bptt_setup()
    mdp = LQR.generate(s_dim=2, a_dim=1, horizon=50)
    agent = PPO_BPTT(mdp.info, policy, **alg_params)

    n_samples, dim_env_state, dim_action = 8, 2, 1
    states = torch.arange(n_samples * dim_env_state, dtype=torch.float32).reshape(n_samples, dim_env_state)
    actions = torch.arange(n_samples * dim_action, dtype=torch.float32).reshape(n_samples, dim_action)
    policy_states = torch.arange(n_samples * 4, dtype=torch.float32).reshape(n_samples, *policy.policy_state_shape)
    last = torch.tensor([0, 0, 1, 0, 0, 0, 0, 1])
    absorbing = torch.zeros(n_samples)

    batch = Batch(states, actions, torch.zeros(n_samples), states, absorbing, last, policy_state=policy_states,
                  next_policy_state=policy_states)
    sequences, _ = agent._transform_to_sequences(batch, states)

    assert torch.equal(sequences.lengths, torch.tensor([1, 2, 3, 1, 2, 3, 4, 5]))
    assert torch.equal(sequences.state[4][:2], states[3:5])
    assert torch.equal(sequences.policy_state[4], policy_states[3])


@pytest.mark.parametrize('device', devices())
def test_PPO_BPTT_grid(device):
    torch.manual_seed(1)
    policy, alg_params = make_bptt_setup(use_prev_action=True, action_history_length=2)
    agent = PPO_BPTT(LQR.generate(s_dim=2, a_dim=1, horizon=50).info, policy, truncation_length=3, **alg_params)
    info = DatasetInfo(env_backend='torch', agent_backend='torch', env_device=device, agent_device=device,
                       horizon=50, gamma=.9, state_shape=(2,), state_dtype=torch.float32, action_shape=(1,),
                       action_dtype=torch.float32, policy_state_shape=policy.policy_state_shape, n_envs=3)
    grid = VectorizedDataset(info, n_steps=30)
    mask = torch.tensor([[0, 1, 1], [1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=torch.bool)
    last = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    absorbing = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                             dtype=torch.bool)
    for t in range(len(mask)):
        step = (torch.randn(3, 2), torch.randn(3, 1), torch.randn(3), torch.randn(3, 2), absorbing[t], last[t],
                torch.randn(3, *policy.policy_state_shape), torch.randn(3, *policy.policy_state_shape))
        grid.append_vectorized(tuple(x.to(device) for x in step), [{}] * 3, mask[t].to(device))
    rows, envs = torch.nonzero(mask, as_tuple=True)
    order = torch.argsort(envs * len(mask) + rows, stable=True)

    def V(state, policy_state, lengths=None, action_history=None):
        return state[:, 0, 0] - .5 * state[:, -1, 1] + action_history[:, 0, -1, 0] + policy_state[:, 0, 0]

    results = list()
    for dataset in (grid, grid.flatten()):
        batch = agent.history_manager.parse_history(dataset, get_policy_state=True)
        sequences, state_old = agent._transform_to_sequences(batch, batch.state)
        results.append((sequences, state_old, *agent.compute_gae(V, sequences, .9, .95)))
    (grid_sequences, *grid_values), (flat_sequences, *flat_values) = results

    assert grid_sequences.is_vectorized and not flat_sequences.is_vectorized
    assert torch.equal(grid_sequences.lengths[order], torch.tensor([1, 2, 1, 2, 3, 1, 1, 2, 1, 2, 3, 1, 2, 3, 3, 1, 2]))
    for name in ('state', 'next_state', 'action', 'action_history', 'next_action_history', 'policy_state',
                 'next_policy_state', 'lengths'):
        value = getattr(grid_sequences, name)
        assert torch.equal(value[order.to(value.device)], getattr(flat_sequences, name))
    for grid_value, flat_value in zip(grid_values, flat_values):
        assert grid_value.device.type == device and torch.equal(grid_value[order.to(device)], flat_value)
