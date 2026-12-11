import numpy as np


def discrete_action(env):
    return [np.random.randint(env.info.action_space.n)]


def box_action(env):
    return [np.random.rand(env.info.action_space.shape[0])]


def scalar_action(env):
    return [np.random.rand()]


def rollout(env, action, n_steps=10, render=False):
    env.reset()
    if render:
        env.render()

    states, snapshots = list(), list()
    for _ in range(n_steps):
        state, _, _, _ = env.step(action(env))
        states.append(state)
        snapshots.append(np.copy(state))

    for state, snapshot in zip(states, snapshots):
        assert np.allclose(state, snapshot)

    if render:
        env.render()

    return state


def constant_rollout(env, action, n_steps=20):
    env.reset()
    observations = list()
    for _ in range(n_steps):
        observation, _, _, _ = env.step(action)
        assert len(observation) == len(env.info.observation_space.low)
        assert len(observation) == len(env.info.observation_space.high)
        observations.append(observation)

    return observations
