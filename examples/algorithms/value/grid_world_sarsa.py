"""
Simple script to solve a grid world or the taxi problem with SARSA(lambda).

Both environments are finite MDPs, so the return of the optimal policy can be computed exactly with value iteration
and used as a reference for the learned one.
The grid world needs no eligibility trace, and is solved by the plain SARSA (lambda set to zero).
The taxi problem requires eligibility trace: the goal reward has to travel back past the pick-ups, and a one-step update
leaves the agent collecting a single passenger. A long trace carries the reward along the whole trajectory, and the
optimal route is found on a good share of the runs.

"""
import argparse

import numpy as np

from mushroom_rl.algorithms.value import SARSALambda
from mushroom_rl.core import Core, Logger
from mushroom_rl.environments import GridWorld, Taxi
from mushroom_rl.policy import EpsGreedy
from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.solvers.dynamic_programming import value_iteration
from mushroom_rl.utils.experiments import get_data_dir


def build_env(env_name):
    """
    Build the requested environment from its map, together with the length of the run and the trace decay it
    needs to be solved.

    """
    maps = get_data_dir(__file__) / 'grid_world'

    if env_name == 'grid_world':
        return GridWorld.from_file(maps / 'grid.txt', prob=.9), 20000, 0.
    else:
        return Taxi.from_file(maps / 'taxi.txt', goal_rewards=(0, 1, 5)), 100000, .95


def experiment(env_name, seed=None):
    np.random.seed(seed)

    # Environment
    env, n_steps, lambda_coeff = build_env(env_name)

    logger = Logger(env.name(), results_dir=None)
    logger.log_experiment_info(SARSALambda, env, n_steps=n_steps, lambda_coeff=lambda_coeff)

    # Policy
    epsilon = Parameter(value=.1)
    pi = EpsGreedy(epsilon=epsilon)

    # Agent
    learning_rate = Parameter(value=.1)
    agent = SARSALambda(env.info, pi, learning_rate, lambda_coeff)

    # Core
    core = Core(agent, env, logger=logger)

    # Optimal return, computed by dynamic programming on the transition and reward matrices
    value_optimal = value_iteration(env.p, env.r, env.info.gamma, 1e-8)
    logger.info(f'J optimal: {env.iota.dot(value_optimal)}')

    # Visualize initial policy
    core.evaluate(n_steps=50, render=True)

    # Initial policy evaluation
    dataset = core.evaluate(n_episodes=100, greedy=True)
    logger.info(f'J start: {dataset.discounted_return.mean()}')

    # Train
    core.learn(n_steps=n_steps, n_steps_per_fit=1)

    # Final policy evaluation
    dataset = core.evaluate(n_episodes=100, greedy=True)
    logger.info(f'J final: {dataset.discounted_return.mean()}')

    # Visualize final policy
    core.evaluate(n_steps=50, render=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=['grid_world', 'taxi'], default='grid_world', help='the environment to solve')
    parser.add_argument('--seed', type=int, default=None, help='seed of the experiment, random when not given')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    experiment(args.env, seed=args.seed)
