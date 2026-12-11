"""
This script shows how to run the Isaac Sim quadruped locomotion environments, solving them with RudinPPO.

The three quadrupeds share the same reward structure and training setup, and differ only in the robot: the
Unitree A1, the Honey Badger and the Silver Badger, the last of which adds a spine joint.

"""
import argparse
import logging

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from tqdm import trange

from mushroom_rl.core import Core, Logger
from mushroom_rl.algorithms.actor_critic import RudinPPO
from mushroom_rl.policy import GaussianTorchPolicy
from mushroom_rl.rl_utils.preprocessors import StandardizationPreprocessor
from mushroom_rl.utils.isaac_sim import IsaacLauncher
from mushroom_rl.utils import TorchUtils
from mushroom_rl.utils.experiments import get_log_dir
from mushroom_rl.approximators.parametric.networks import ActorNetwork

# Isaac Sim has to be running before its environments can be imported
IsaacLauncher.launch(headless=True)

# mute an INFO log that garbles the tqdm bars
logging.getLogger("isaacsim.asset.transformer.rules.utils").setLevel(logging.WARNING)

from mushroom_rl.environments.isaacsim_envs import A1Isaac, HoneyBadgerIsaac, SilverBadgerIsaac

ROBOTS = dict(a1=A1Isaac, honey_badger=HoneyBadgerIsaac, silver_badger=SilverBadgerIsaac)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=list(ROBOTS), default='a1', help='the quadruped to train')
    parser.add_argument('--no-render', action='store_false', dest='render',
                        help='skip rendering/recording the evaluations')

    return parser.parse_args()


def experiment(alg, robot, n_epochs, n_steps, n_steps_per_fit, n_episodes_test, alg_params, policy_params, n_envs=4096,
               horizon=1000, render=True, seed=None):
    np.random.seed(seed)
    if seed is not None:
        torch.manual_seed(seed)

    # Environment
    env = ROBOTS[robot](n_envs, horizon, True)

    logger = Logger(f'RudinPPO_{robot}', results_dir=get_log_dir(__file__), log_console=True,
                    use_timestamp=True)
    logger.log_experiment_info(alg, env, n_epochs=n_epochs, n_steps=n_steps,
                               n_steps_per_fit=n_steps_per_fit, n_episodes_test=n_episodes_test,
                               n_envs=n_envs, horizon=horizon, robot=robot, **alg_params, **policy_params)

    # Policy
    policy = GaussianTorchPolicy(ActorNetwork,
                                 env.info.observation_space.shape,
                                 env.info.action_space.shape,
                                 **policy_params)

    # Agent
    critic_params = dict(network=ActorNetwork,
                         optimizer={'class': optim.Adam,
                                    'params': {'lr': 1e-3, 'fused': True}},
                         loss=F.mse_loss,
                         n_features=[512, 256, 128],
                         batch_size=int((4096 * 24) / 16),
                         use_cuda=True,
                         input_shape=env.info.observation_space.shape,
                         output_shape=())

    agent = alg(env.info, policy, critic_params=critic_params, **alg_params)
    agent.add_agent_preprocessor(StandardizationPreprocessor(env.info, backend='torch'))

    # Algorithm
    core = Core(agent, env, logger=logger)

    # RUN
    dataset = core.evaluate(n_episodes=n_episodes_test, render=render, record=render)

    J = dataset.discounted_return.mean().item()
    R = dataset.undiscounted_return.mean().item()
    E = agent.policy.entropy().item()
    V = agent._V(dataset.get_init_states()).mean().detach().item()

    logger.log_evaluation(0, J=J, R=R, entropy=E, V=V)

    for it in trange(n_epochs, leave=False):
        core.learn(n_steps=n_steps, n_steps_per_fit=n_steps_per_fit)

        # record the run only once every five epochs, to keep the videos to a manageable size
        record = render and ((it + 1) % 5 == 0 or it == n_epochs - 1)
        dataset = core.evaluate(n_episodes=n_episodes_test, render=record, record=record)

        J = dataset.discounted_return.mean().item()
        R = dataset.undiscounted_return.mean().item()
        E = agent.policy.entropy().item()
        V = agent._V(dataset.get_init_states()).mean().detach().item()

        logger.log_evaluation(it + 1, J=J, R=R, entropy=E, V=V)

        del dataset


if __name__ == '__main__':
    args = parse_args()

    TorchUtils.set_default_device('cuda:0')

    ppo_params = dict(actor_optimizer={'class': optim.Adam,
                                       'params': {'lr': 1e-3, 'fused': True},
                                       'clipping': {'method': torch.nn.utils.clip_grad_norm_,
                                                    'params': {'max_norm': 1.}}},
                      n_epochs_policy=5,
                      batch_size=int((4096 * 24) / 16),
                      eps_ppo=.2,
                      lam=.95,
                      ent_coeff=0.01)

    policy_params = dict(std_0=1., n_features=[512, 256, 128], use_cuda=True)

    experiment(alg=RudinPPO, robot=args.robot, n_epochs=40, n_steps=4096 * 24 * 50, n_steps_per_fit=4096 * 24,
               n_episodes_test=256, alg_params=ppo_params, policy_params=policy_params, render=args.render)
