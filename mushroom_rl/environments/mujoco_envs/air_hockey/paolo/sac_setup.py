import torch.optim as optim
import torch.nn.functional as F

from mushroom_rl.algorithms.actor_critic import SAC
from mushroom_rl.approximators.parametric import TorchApproximator
from mushroom_rl.policy import SquashedGaussianTorchPolicy
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.networks import SACActorNetwork, SACCriticNetwork


def build_sac(mdp, lr=5e-4, lr_alpha=5e-4, batch_size=64, initial_replay_size=2000, max_replay_size=200000,
              warmup_transitions=2000, tau=1e-3, target_entropy=-3, n_features=(128, 128)):
    """Paolo's SAC settings (configs/defaults/defaults.yaml + sac.yaml) as defaults."""
    obs_shape = mdp.info.observation_space.shape
    act_shape = mdp.info.action_space.shape
    n_features = list(n_features)

    actor_params = dict(network=SACActorNetwork, input_shape=obs_shape, output_shape=act_shape,
                        n_features=n_features, activation='relu')
    policy = SquashedGaussianTorchPolicy(TorchApproximator(**actor_params), TorchApproximator(**actor_params),
                                         mdp.info.action_space.low, mdp.info.action_space.high, -20, 2)

    critic_params = dict(network=SACCriticNetwork, input_shape=(obs_shape[0] + act_shape[0],),
                         output_shape=(1,), n_features=n_features, activation='relu',
                         optimizer={'class': optim.Adam, 'params': {'lr': lr}}, loss=F.mse_loss)

    return SAC(mdp.info, policy, {'class': optim.Adam, 'params': {'lr': lr}}, critic_params,
               batch_size=batch_size, initial_replay_size=initial_replay_size, max_replay_size=max_replay_size,
               warmup_transitions=warmup_transitions, tau=tau, lr_alpha=lr_alpha, target_entropy=target_entropy)
