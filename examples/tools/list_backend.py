"""
This script runs the Mountain Car experiment on the ``'list'`` dataset backend.

When the environment horizon is not finite the collected dataset cannot be pre-allocated, so MushroomRL
automatically switches its storage to the ``'list'`` backend, which grows the dataset one step at a time. No
change to the agent is required.

An environment can also request this backend directly by declaring ``'list'`` in its ``EnvInfo``, which is
convenient when its states or actions are structured, non-array objects.

"""
import numpy as np

from mushroom_rl.algorithms.value import TrueOnlineSARSALambda
from mushroom_rl.core import Core, Logger
from mushroom_rl.environments import Gymnasium
from mushroom_rl.features import Features
from mushroom_rl.features.tiles import Tiles
from mushroom_rl.policy import EpsGreedy
from mushroom_rl.rl_utils.parameters import Parameter


def experiment(alpha, n_episodes, n_steps_test, seed=0):
    np.random.seed(seed)

    # Environment
    env = Gymnasium(name='MountainCar-v0', horizon=np.inf, gamma=1.)
    env.seed(seed)

    logger = Logger('list_backend', results_dir=None)
    logger.log_experiment_info(TrueOnlineSARSALambda, env, alpha=alpha, n_episodes=n_episodes,
                               n_steps_test=n_steps_test)

    # Policy
    epsilon = Parameter(value=0.)
    pi = EpsGreedy(epsilon=epsilon)

    # Agent
    n_tilings = 10
    tilings = Tiles.generate(n_tilings, [10, 10],
                             env.info.observation_space.low,
                             env.info.observation_space.high)
    features = Features(tilings)

    learning_rate = Parameter(alpha / n_tilings)

    approximator_params = dict(input_shape=env.info.observation_space.shape,
                               output_shape=(env.info.action_space.n,),
                               n_actions=env.info.action_space.n,
                               phi=features)
    algorithm_params = {'learning_rate': learning_rate,
                        'lambda_coeff': .9}

    agent = TrueOnlineSARSALambda(env.info, pi,
                                  approximator_params=approximator_params,
                                  **algorithm_params)

    # Algorithm
    core = Core(agent, env, logger=logger)

    # Evaluate
    logger.info(f'- Evaluating the random policy for {n_steps_test} steps')
    dataset = core.evaluate(n_steps=n_steps_test, render=False)
    R = dataset.compute_J(skip_incomplete=False).mean()
    logger.info(f'R: {R}')

    episode_length = dataset.episodes_length
    if len(episode_length) > 0:
        logger.info(f'completed episodes: {len(episode_length)}, mean episode length: {episode_length.mean()}')
    else:
        logger.info(f'episode length: {len(dataset)}, episode not completed')

    # Train
    logger.info(f'- Learning for {n_episodes} episodes')
    core.learn(n_episodes=n_episodes, n_steps_per_fit=1, render=False)

    # Visualize the final policy
    logger.info('- Evaluating the learned policy for one episode')
    dataset = core.evaluate(n_episodes=1, render=True)
    R = dataset.undiscounted_return.mean()
    logger.info(f'R: {R}')
    logger.info(f'episode length: {dataset.episodes_length.item()}')

    logger.weak_line()
    logger.info(f'dataset backend: {dataset.backend.get_backend_name()}')


if __name__ == '__main__':
    experiment(alpha=.1, n_episodes=100, n_steps_test=10000)
