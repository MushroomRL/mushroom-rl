import argparse

import numpy as np

import torch
import torch.optim as optim
import torch.nn.functional as F

from tqdm import trange

from mushroom_rl.algorithms.actor_critic import SAC
from mushroom_rl.core import Core, Logger
from mushroom_rl.environments.mujoco_envs.air_hockey import AirHockeyHit
from mushroom_rl.approximators.parametric import TorchApproximator
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.networks import SACActorNetwork, SACCriticNetwork
from mushroom_rl.policy import SquashedGaussianTorchPolicy
from mushroom_rl.utils.torch_utils import TorchUtils
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.metrics import evaluate

from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.air_hockey_paolo_hit import AirHockeyPaoloHit

def experiment(n_epochs, n_steps, n_episodes_test, render=True, use_cuda=False, seed=None):
    np.random.seed(seed)
    if seed is not None:
        torch.manual_seed(seed)

    if use_cuda:
        assert torch.cuda.is_available(), 'CUDA was requested, but it is not available on this machine.'

    TorchUtils.set_default_device('cuda:0' if use_cuda else 'cpu')

    # MDP
    # horizon = 300
    # gamma = 0.99
    # mdp = AirHockeyHit(n_intermediate_steps=4, gamma=gamma, horizon=horizon)
    mdp = AirHockeyPaoloHit()

    # logger = Logger(SAC.name(), results_dir=None)
    logger = Logger(SAC.name(), results_dir=f'sac_results/seed_{seed}')
    logger.log_experiment_info(SAC, mdp, n_epochs=n_epochs, n_steps=n_steps, n_episodes_test=n_episodes_test)

    
    # Settings of the original file configs/sac_planar_air_hockey.yaml (the other planar SAC config)
    initial_replay_size = 10000
    max_replay_size = 200000
    batch_size = 64
    n_features = [128, 128]
    warmup_transitions = 10000
    tau = 0.001
    lr = 2e-4
    lr_alpha = 3e-5

    # Second set of values, from configs/defaults/defaults.yaml + sac.yaml.
    # It reached a success rate of 0.995 +- 0.02.
    # initial_replay_size = 2000
    # warmup_transitions = 2000
    # lr = 5e-4
    # lr_alpha = 5e-4
    # Rest of the hyperparamters are the same

    # Approximator
    actor_input_shape = mdp.info.observation_space.shape
    actor_mu_params = dict(network=SACActorNetwork,
                           n_features=n_features,
                           input_shape=actor_input_shape,
                           output_shape=mdp.info.action_space.shape)
    actor_sigma_params = dict(network=SACActorNetwork,
                              n_features=n_features,
                              input_shape=actor_input_shape,
                              output_shape=mdp.info.action_space.shape)

    policy = SquashedGaussianTorchPolicy(TorchApproximator(**actor_mu_params), TorchApproximator(**actor_sigma_params),
                                         mdp.info.action_space.low, mdp.info.action_space.high, -20, 2)

    actor_optimizer = {'class': optim.Adam,
                       'params': {'lr': lr}}

    # Critic
    critic_input_shape = (actor_input_shape[0] + mdp.info.action_space.shape[0],)
    critic_params = dict(network=SACCriticNetwork,
                         optimizer={'class': optim.Adam,
                                    'params': {'lr': lr}},
                         loss=F.mse_loss,
                         n_features=n_features,
                         input_shape=critic_input_shape,
                         output_shape=(1,))

    # Agent
    agent = SAC(mdp.info, policy, actor_optimizer, critic_params, batch_size, initial_replay_size, max_replay_size,
                warmup_transitions, tau, lr_alpha, target_entropy=-3)

    # Algorithm
    core = Core(agent, mdp, logger=logger)

    # RUN
    logger.log_evaluation(0, **evaluate(core, n_episodes_test))

    core.learn(n_steps=initial_replay_size, n_steps_per_fit=initial_replay_size, quiet=True)

    for n in trange(n_epochs, leave=False):
        core.learn(n_steps=n_steps, n_steps_per_fit=1, quiet=True)
        logger.log_evaluation(n + 1, **evaluate(core, n_episodes_test))
        if (n + 1) % 20 == 0:
            agent.save(f'sac_results/seed_{seed}/agent_{n + 1}.msh', full_save=True)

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

    experiment(n_epochs=200, n_steps=10000, n_episodes_test=25, render=args.render, use_cuda=args.use_cuda,
               seed=args.seed)