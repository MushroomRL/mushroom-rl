import numpy as np

from helper.dummies import FakeLogger
from helper.utils import TestUtils as tu

from mushroom_rl.algorithms.value import LSPI
from mushroom_rl.core import Core
from mushroom_rl.environments import CartPole
from mushroom_rl.features import Features
from mushroom_rl.features.basis import PolynomialBasis
from mushroom_rl.policy import EpsGreedy
from mushroom_rl.rl_utils.parameters import Parameter


def learn_lspi(logger=None):
    np.random.seed(1)

    # Environment
    env = CartPole()

    # Policy
    epsilon = Parameter(value=1.)
    pi = EpsGreedy(epsilon=epsilon)

    # Agent
    basis = [PolynomialBasis()]
    features = Features(basis)

    fit_params = dict()
    approximator_params = dict(input_shape=env.info.observation_space.shape,
                               output_shape=(env.info.action_space.n,),
                               n_actions=env.info.action_space.n,
                               phi=features)
    agent = LSPI(env.info, pi, approximator_params=approximator_params, fit_params=fit_params)
    if logger is not None:
        agent.set_logger(logger)

    # Algorithm
    core = Core(agent, env)

    # Train
    core.learn(n_episodes=10, n_episodes_per_fit=10)

    return agent


def test_lspi(tmpdir):
    agent = learn_lspi()
    w = agent.approximator.get_weights()
    w_test = np.array([-2.16560510, -2.14549112, -2.39790184])

    assert np.allclose(w, w_test)

    tu.assert_save_load(agent, tmpdir / 'agent.msh')

    logger = FakeLogger()

    assert np.allclose(learn_lspi(logger).approximator.get_weights(), w_test)
    assert logger.keys() == {'critic/weights_delta_norm', 'policy/epsilon'}
