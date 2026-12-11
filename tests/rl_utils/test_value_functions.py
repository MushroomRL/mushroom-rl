import numpy as np
import pytest
import torch

from helper.arrays import assert_equal, make_array
from helper.cases import backend_devices, devices

from mushroom_rl.policy import DeterministicPolicy
from mushroom_rl.environments.segway import Segway
from mushroom_rl.core import Batch, Core, Agent
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.vectorized_dataset import VectorizedDataset
from mushroom_rl.approximators.parametric import LinearApproximator, TorchApproximator
from mushroom_rl.approximators.parametric.networks import LinearNetwork
from mushroom_rl.rl_utils.value_functions import compute_advantage, compute_gae, compute_advantage_montecarlo, \
    discounted_reverse_sum


def test_advantage_montecarlo():
    def advantage_montecarlo(V, s, ss, r, absorbing, last, gamma):
        with torch.no_grad():
            q = torch.zeros(len(r))
            v = V(s)

            for rev_k in range(len(r)):
                k = len(r) - rev_k - 1
                if last[k] or rev_k == 0:
                    q_next = V(ss[k]).item()
                q_next = r[k] + gamma * q_next * (1 - absorbing[k].int())
                q[k] = q_next

            adv = q - v
            return q, adv

    torch.manual_seed(42)
    _value_functions_tester(compute_advantage_montecarlo, advantage_montecarlo, 0.99)


def test_compute_gae():
    def gae(V, s, ss, r, absorbing, last, gamma, lam):
        with torch.no_grad():
            v = V(s)
            v_next = V(ss)
            gen_adv = torch.empty_like(v)
            for rev_k in range(len(v)):
                k = len(v) - rev_k - 1
                if last[k] or rev_k == 0:
                    gen_adv[k] = r[k] - v[k]
                    if not absorbing[k]:
                        gen_adv[k] += gamma * v_next[k]
                else:
                    gen_adv[k] = r[k] - v[k] + gamma * v_next[k] + gamma * lam * gen_adv[k + 1]
            return gen_adv + v, gen_adv

    torch.manual_seed(42)
    _value_functions_tester(compute_gae, gae, 0.99, 0.95)


def _value_functions_tester(test_fun, correct_fun, *args):
    mdp = Segway()
    V = TorchApproximator(input_shape=mdp.info.observation_space.shape, output_shape=(),
                          network=LinearNetwork, use_bias=True, loss=torch.nn.MSELoss(),
                          optimizer={'class': torch.optim.Adam, 'params': {'lr': 0.001}})

    batch = _get_episodes(mdp, 10)
    state, _, reward, next_state, absorbing, last = batch

    correct_v, correct_adv = correct_fun(V, state, next_state, reward, absorbing, last, *args)
    v, adv = test_fun(V, batch, *args)

    assert torch.allclose(v, correct_v)
    assert torch.allclose(adv, correct_adv)

    V.fit(state, correct_v)

    correct_v, correct_adv = correct_fun(V, state, next_state, reward, absorbing, last, *args)
    v, adv = test_fun(V, batch, *args)

    assert torch.allclose(v, correct_v)
    assert torch.allclose(adv, correct_adv)


def _get_episodes(mdp, n_episodes=100):
    mu = np.array([6.31154476, 3.32346271, 0.49648221])

    approximator = LinearApproximator(input_shape=mdp.info.observation_space.shape,
                                      output_shape=mdp.info.action_space.shape,
                                      weights=mu)

    policy = DeterministicPolicy(approximator)

    agent = Agent(mdp.info, policy)
    core = Core(agent, mdp)
    dataset = core.evaluate(n_episodes=n_episodes)

    return dataset.parse(to='torch')


def _edge_case_setup(last):
    V = TorchApproximator(input_shape=(3,), output_shape=(), network=LinearNetwork, use_bias=True,
                          loss=torch.nn.MSELoss(),
                          optimizer={'class': torch.optim.Adam, 'params': {'lr': 0.001}})

    n_steps = len(last)
    state = torch.randn(n_steps, 3)
    next_state = torch.cat([state[1:], torch.randn(1, 3)])
    ends = last.clone()
    ends[-1] = True
    next_state[ends] = torch.randn(int(ends.sum()), 3)

    return V, state, next_state, torch.randn(n_steps)


def edge_cases():
    return [pytest.param('ragged', [0, 0, 1, 1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0], id='ragged'),
            pytest.param('ragged_absorbing', [0, 0, 1, 1, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 0, 1], id='ragged_absorbing'),
            pytest.param('truncated', [0, 0, 1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], id='truncated'),
            pytest.param('single_boundary', [0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], id='single_boundary'),
            pytest.param('no_boundary', [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], id='no_boundary'),
            pytest.param('all_terminal', [1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0], id='all_terminal')]


@pytest.mark.parametrize('case, last, absorbing', edge_cases())
def test_edge_cases(case, last, absorbing):
    torch.manual_seed(42)

    last = torch.tensor(last, dtype=torch.bool)
    absorbing = torch.tensor(absorbing, dtype=torch.bool)
    V, state, next_state, reward = _edge_case_setup(last)

    batch = Batch(state, None, reward, next_state, absorbing, last)

    q, adv = compute_advantage_montecarlo(V, batch, 0.99)
    v_target, gen_adv = compute_gae(V, batch, 0.99, 0.95)

    expected = torch.tensor(np.load(f'tests/rl_utils/data/test_edge_cases_{case}.npy'))
    q_test, adv_test, v_target_test, gen_adv_test = expected

    assert torch.allclose(q, q_test)
    assert torch.allclose(adv, adv_test)
    assert torch.allclose(v_target, v_target_test)
    assert torch.allclose(gen_adv, gen_adv_test)


def test_advantage():
    torch.manual_seed(42)
    absorbing = torch.tensor([0, 0, 1, 0, 1], dtype=torch.bool)
    V, state, next_state, reward = _edge_case_setup(absorbing)

    batch = Batch(state, None, reward, next_state, absorbing, absorbing.clone())

    q, adv = compute_advantage(V, batch, .9)

    with torch.no_grad():
        q_test = reward + .9 * V(next_state) * ~absorbing
        adv_test = q_test - V(state)

    assert q.shape == (5,) and adv.shape == (5,)
    assert torch.allclose(q, q_test) and torch.allclose(adv, adv_test)

    V = TorchApproximator(input_shape=(3,), output_shape=(1,), network=LinearNetwork)
    for compute, params in [(compute_advantage, ()), (compute_gae, (.95,)), (compute_advantage_montecarlo, ())]:
        with pytest.raises(AssertionError):
            compute(V, batch, .9, *params)


@pytest.mark.parametrize('device', devices())
def test_grid(device):
    torch.manual_seed(42)
    info = DataBufferInfo(env_backend='torch', agent_backend='torch', env_device=device, agent_device=device,
                          horizon=10, gamma=.9, state_shape=(2,), state_dtype=torch.float32, action_shape=(1,),
                          action_dtype=torch.float32, policy_state_shape=None, n_envs=3)
    grid = VectorizedDataset(info, n_steps=30)
    mask = torch.tensor([[0, 1, 1], [1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=torch.bool)
    last = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    absorbing = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                             dtype=torch.bool)
    for t in range(len(mask)):
        step = (torch.randn(3, 2), torch.zeros(3, 1), torch.randn(3), torch.randn(3, 2), absorbing[t], last[t])
        grid.append_vectorized(tuple(x.to(device) for x in step), {}, mask[t].to(device))
    grid_batch, flat_batch = grid.parse(device=device), grid.flatten().parse(device=device)
    rows, envs = torch.nonzero(mask, as_tuple=True)
    order = torch.argsort(envs * len(mask) + rows, stable=True).to(device)

    def V(state, action_history=None):
        return state[:, 0] * .5 - state[:, 1]

    for compute, params in [(compute_gae, (.95,)), (compute_advantage_montecarlo, ())]:
        grid_value, grid_adv = compute(V, grid_batch, .9, *params)
        flat_value, flat_adv = compute(V, flat_batch, .9, *params)

        assert grid_value.device.type == device and grid_adv.device.type == device
        assert torch.equal(grid_value[order], flat_value) and torch.equal(grid_adv[order], flat_adv)


@pytest.mark.parametrize('backend, device', backend_devices('numpy', 'torch'))
def test_discounted_reverse_sum(backend, device):
    values = make_array(backend, [1., 2., 3., 4., 5.], device)
    reset = make_array(backend, [False, True, False, False, False], device)

    assert_equal(discounted_reverse_sum(values, .5, reset), [2., 2., 6.25, 6.5, 5.], backend, device)
    assert_equal(values, [1., 2., 3., 4., 5.], backend, device)

    values = make_array(backend, [[1., 4.], [2., 2.], [4., 1.]], device)
    reset = make_array(backend, [[False, True], [False, False], [False, False]], device)

    assert_equal(discounted_reverse_sum(values, .5, reset), [[3., 4.], [4., 2.5], [4., 1.]], backend, device)
    assert_equal(discounted_reverse_sum(values[:1], .5, reset[:1]), [[1., 4.]], backend, device)
    assert len(discounted_reverse_sum(values[:0], .5, reset[:0])) == 0
