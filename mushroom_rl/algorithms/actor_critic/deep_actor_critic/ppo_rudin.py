import torch

from mushroom_rl.algorithms.actor_critic.deep_actor_critic import PPO
from mushroom_rl.utils.minibatches import minibatch_generator
from mushroom_rl.rl_utils.value_functions import compute_gae


class RudinPPO(PPO):
    """
    Extended PPO algorithm, with a learning rate adapted to the KL divergence.
    "Learning to walk in minutes using massively parallel deep reinforcement learning"
    Rudin N. et al. 2022.

    """

    def __init__(self, env_info, policy, actor_optimizer, critic_params, n_epochs_policy, batch_size, eps_ppo, lam,
                 ent_coeff=0.0, critic_fit_params=None, schedule='adaptive', desired_kl=0.01, history_length=1,
                 action_history_length=0, device=None):
        super().__init__(env_info, policy, actor_optimizer, critic_params, n_epochs_policy, batch_size, eps_ppo,
                         lam, ent_coeff, critic_fit_params, history_length=history_length,
                         action_history_length=action_history_length, device=device)

        self._schedule = schedule
        self._desired_kl = desired_kl
        if self._adaptive:
            assert all(params.get('capturable') or params.get('fused')
                       for params in (actor_optimizer['params'], critic_params['optimizer']['params'])), \
                "The adaptive schedule requires actor and critic optimizers built with capturable=True or fused=True."
        self._actor_learning_rate = torch.tensor(actor_optimizer['params']['lr'], device=self._info.device)
        self._critic_learning_rate = torch.tensor(critic_params['optimizer']['params']['lr'], device=self._info.device)

        self._add_save_attr(
            _schedule='primitive',
            _desired_kl='primitive',
            _actor_learning_rate='torch',
            _critic_learning_rate='torch',
        )

    def fit(self, dataset):
        self._log_iteration_start()

        batch, state_old = self._parse_dataset(dataset)

        v_target, adv = compute_gae(self._V, batch, self.env_info.gamma, self._lambda())
        adv = (adv - torch.mean(adv)) / (torch.std(adv) + 1e-8)

        adv = adv.detach()
        v_target = v_target.detach()

        with torch.no_grad():
            old_pol_dist = self.policy.distribution(state_old, action_history=batch.action_history)

        old_log_p = old_pol_dist.log_prob(batch.action).detach()

        self._V.fit(batch.critic_state, v_target, action_history=batch.action_history, **self._critic_fit_params)

        kl, entropy = self._update_policy(batch.state, batch.action, adv, old_log_p, old_pol_dist,
                                          batch.action_history)

        self._log_info(dataset, kl, entropy)

    def _update_policy(self, obs, act, adv, old_log_p, old_pol_dist, action_history=None):
        tensors = (obs, act, adv, old_log_p, old_pol_dist) if action_history is None \
            else (obs, act, adv, old_log_p, old_pol_dist, action_history)
        kls = list()
        entropies = list()
        for epoch in range(self._n_epochs_policy()):
            for batch in minibatch_generator(self._batch_size(), *tensors, device=self._info.device):
                obs_i, act_i, adv_i, old_log_p_i, old_dist_i, *rest = batch
                action_history_i = rest[0] if rest else None

                dist = self.policy.distribution(obs_i, action_history=action_history_i)

                with torch.no_grad():
                    kl = torch.mean(torch.distributions.kl.kl_divergence(old_dist_i, dist))
                    self._adapt_learning_rate(kl)

                prob_ratio = torch.exp(dist.log_prob(act_i) - old_log_p_i)
                clipped_ratio = torch.clamp(prob_ratio, 1 - self._eps_ppo(), 1 + self._eps_ppo.get_value())
                entropy = self.policy.entropy(obs_i, action_history=action_history_i)
                loss = -torch.mean(torch.min(prob_ratio * adv_i, clipped_ratio * adv_i))
                loss -= self._ent_coeff() * entropy
                self._optimize_actor_parameters(loss)

                kls.append(kl)
                entropies.append(entropy.detach())

        return torch.stack(kls).mean(), torch.stack(entropies).mean()

    def _adapt_learning_rate(self, kl):
        if self._adaptive:
            decrease = kl > 2.0 * self._desired_kl
            increase = (kl > 0.0) & (kl < 0.5 * self._desired_kl)
            self._actor_learning_rate = self._adapted(self._actor_learning_rate, decrease, increase)
            self._critic_learning_rate = self._adapted(self._critic_learning_rate, decrease, increase)

            for param_group in self._optimizer.param_groups:
                param_group['lr'] = self._actor_learning_rate

            self._V.set_learning_rate(self._critic_learning_rate)

    @staticmethod
    def _adapted(learning_rate, decrease, increase):
        return torch.where(decrease, torch.clamp(learning_rate / 1.5, min=1e-5),
                           torch.where(increase, torch.clamp(learning_rate * 1.5, max=1e-2), learning_rate))

    @property
    def _adaptive(self):
        return self._schedule == 'adaptive' and bool(self._desired_kl)
