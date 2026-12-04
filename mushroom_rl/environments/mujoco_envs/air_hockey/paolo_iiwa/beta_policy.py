from itertools import chain

import numpy as np
import torch
from torch.distributions import AffineTransform, Beta, TransformedDistribution

from mushroom_rl.policy import TorchPolicy
from mushroom_rl.utils.torch_utils import TorchUtils


class BetaTorchPolicy(TorchPolicy):
    """
    Port of Paolo's BetaPolicy (directional_atacom/utils/beta_policy.py) to the MushroomRL 2.0 TorchPolicy interface.
    The action is a Beta distribution, whose two parameters are ``softplus(network output) + 1``, mapped affinely to the
    action box [min_a, max_a].

    """
    def __init__(self, alpha_approximator, beta_approximator, min_a, max_a, device=None, validate_args=False):
        """
        Args:
            alpha_approximator (Approximator): computes the (pre softplus) first parameter given a state;
            beta_approximator (Approximator): computes the (pre softplus) second parameter given a state;
            min_a (np.ndarray): minimum action value for each component;
            max_a (np.ndarray): maximum action value for each component.

        """
        super().__init__(device, validate_args=validate_args)

        self._alpha_approximator = alpha_approximator
        self._beta_approximator = beta_approximator

        self._delta_a = TorchUtils.to_float_tensor(.5 * (max_a - min_a), self._device)
        self._central_a = TorchUtils.to_float_tensor(.5 * (max_a + min_a), self._device)

        self._eps_log_prob = 1e-6

        self._add_save_attr(
            _alpha_approximator='mushroom',
            _beta_approximator='mushroom',
            _delta_a='torch',
            _central_a='torch',
            _eps_log_prob='primitive'
        )

    def draw_action(self, state, action_history=None):
        with torch.no_grad():
            return self.distribution(state).rsample()

    def draw_with_log_prob(self, state, action_history=None):
        dist = self.distribution(state)
        a = dist.rsample()
        a = torch.clamp(a, min=self._central_a - self._delta_a + self._eps_log_prob,
                        max=self._central_a + self._delta_a - self._eps_log_prob)
        return a, dist.log_prob(a).sum(dim=1)

    def log_prob(self, state, action, action_history=None):
        clamped_action = torch.clamp(action, self._central_a - self._delta_a + self._eps_log_prob,
                                     self._central_a + self._delta_a - self._eps_log_prob)
        return self.distribution(state).log_prob(clamped_action)

    def entropy(self, state=None, action_history=None):
        _, log_pi = self.draw_with_log_prob(state)
        return -log_pi.mean()

    def distribution(self, state, action_history=None):
        alpha = self._alpha_approximator.predict(state)
        beta = self._beta_approximator.predict(state)

        alpha = torch.nn.functional.softplus(alpha) + 1.
        beta = torch.nn.functional.softplus(beta) + 1.

        return TransformedDistribution(Beta(alpha, beta, validate_args=self._validate_args),
                                       [AffineTransform(self._central_a - self._delta_a, 2 * self._delta_a)],
                                       validate_args=self._validate_args)

    def set_weights(self, weights):
        alpha_weights = weights[:self._alpha_approximator.weights_size]
        beta_weights = weights[self._beta_approximator.weights_size:]

        self._alpha_approximator.set_weights(alpha_weights)
        self._beta_approximator.set_weights(beta_weights)

    def get_weights(self):
        return torch.concatenate([self._alpha_approximator.get_weights(), self._beta_approximator.get_weights()])

    def parameters(self):
        return chain(self._alpha_approximator.parameters(), self._beta_approximator.parameters())
