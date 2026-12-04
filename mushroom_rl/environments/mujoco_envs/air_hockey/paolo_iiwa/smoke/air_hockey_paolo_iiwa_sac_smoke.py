"""SMOKE TEST copy of air_hockey_paolo_iiwa_sac.py: tiny sizes, own results folder, timing prints. Not the real run."""
import argparse
import time

import numpy as np

import torch
import torch.optim as optim
import torch.nn.functional as F

from tqdm import trange

from mushroom_rl.algorithms.actor_critic import SAC
from mushroom_rl.core import Core, Logger
from mushroom_rl.approximators.parametric import TorchApproximator
from mushroom_rl.rl_utils.preprocessors import MinMaxPreprocessor
from mushroom_rl.utils.torch_utils import TorchUtils
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.air_hockey_paolo_iiwa import AirHockeyPaoloIIWAVel
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.beta_policy import BetaTorchPolicy
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.networks import SACActorNetwork, SACCriticNetwork
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.metrics import evaluate


def experiment(n_epochs, n_steps, n_episodes_test, render=True, use_cuda=False, seed=None):
    np.random.seed(seed)
    if seed is not None:
        torch.manual_seed(seed)

    if use_cuda:
        assert torch.cuda.is_available(), 'CUDA was requested, but it is not available on this machine.'

    TorchUtils.set_default_device('cuda:0' if use_cuda else 'cpu')

    # MDP
    mdp = AirHockeyPaoloIIWAVel()

    logger = Logger(SAC.name(), results_dir=f'sac_results_smoke_iiwa/seed_{seed}')
    logger.log_experiment_info(SAC, mdp, n_epochs=n_epochs, n_steps=n_steps, n_episodes_test=n_episodes_test)

    # Settings
    initial_replay_size = 1000
    max_replay_size = 200000
    batch_size = 64
    n_features = [256, 256]
    warmup_transitions = 1000
    tau = 0.001
    lr = 3e-4
    lr_alpha = 1e-5
    init_alpha = 0.4

    # Approximator
    actor_input_shape = mdp.info.observation_space.shape
    actor_alpha_params = dict(network=SACActorNetwork,
                              n_features=n_features,
                              activation='selu',
                              input_shape=actor_input_shape,
                              output_shape=mdp.info.action_space.shape)
    actor_beta_params = dict(network=SACActorNetwork,
                             n_features=n_features,
                             activation='selu',
                             input_shape=actor_input_shape,
                             output_shape=mdp.info.action_space.shape)

    policy = BetaTorchPolicy(TorchApproximator(**actor_alpha_params), TorchApproximator(**actor_beta_params),
                             mdp.info.action_space.low, mdp.info.action_space.high)

    actor_optimizer = {'class': optim.Adam,
                       'params': {'lr': lr}}

    # Critic
    critic_input_shape = (actor_input_shape[0] + mdp.info.action_space.shape[0],)
    critic_params = dict(network=SACCriticNetwork,
                         optimizer={'class': optim.Adam,
                                    'params': {'lr': lr}},
                         loss=F.mse_loss,
                         n_features=n_features,
                         activation='selu',
                         input_shape=critic_input_shape,
                         output_shape=(1,))

    # Agent
    agent = SAC(mdp.info, policy, actor_optimizer, critic_params, batch_size, initial_replay_size, max_replay_size,
                warmup_transitions, tau, lr_alpha, target_entropy=-2)

    # Initial value of the entropy coefficient
    agent._log_alpha = torch.tensor(np.log(init_alpha)).to(agent._log_alpha).requires_grad_(True)
    agent._alpha_optim = optim.Adam([agent._log_alpha], lr=lr_alpha)

    # Min-max normalization of the observations
    agent.add_agent_preprocessor(MinMaxPreprocessor(mdp.info, backend='torch'))

    # Algorithm
    core = Core(agent, mdp, logger=logger)

    # RUN
    logger.log_evaluation(0, **evaluate(core, n_episodes_test))

    t0 = time.time()
    core.learn(n_steps=initial_replay_size, n_steps_per_fit=initial_replay_size, quiet=True)
    logger.info(f'timing: initial fill {initial_replay_size} steps (no fit) {time.time() - t0:.1f}s')

    for n in trange(n_epochs, leave=False):
        t0 = time.time()
        core.learn(n_steps=n_steps, n_steps_per_fit=1, quiet=True)
        t1 = time.time()
        logger.log_evaluation(n + 1, **evaluate(core, n_episodes_test))
        t2 = time.time()
        logger.info(f'timing: epoch {n + 1}: train {n_steps} steps {t1 - t0:.1f}s ({(t1 - t0) / n_steps * 1000:.1f} ms/step), eval {n_episodes_test} episodes {t2 - t1:.1f}s')
        if (n + 1) % 1 == 0:
            agent.save(f'sac_results_smoke_iiwa/seed_{seed}/agent_{n + 1}.msh', full_save=True)

    if render:
        logger.info('Press a button to visualize the air hockey table')
        input()
        core.evaluate(n_episodes=5, render=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-render', action='store_false', dest='render', help='skip the final visualization')
    parser.add_argument('--use-cuda', action='store_true', help='run on the GPU instead of the CPU')
    parser.add_argument('--seed', type=int, default=0, help='seed of the experiment')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    experiment(n_epochs=3, n_steps=1000, n_episodes_test=5, render=args.render, use_cuda=args.use_cuda,
               seed=args.seed)
