from copy import deepcopy

import torch

from mushroom_rl.core import Agent
from mushroom_rl.rl_utils.replay_memory import PrioritizedReplayMemory
from mushroom_rl.rl_utils.parameters import Parameter


class AbstractDQN(Agent):
    """
    Abstract class for every DQN-based approach.

    """

    def __init__(self, mdp_info, policy, approximator, approximator_params, batch_size, target_update_frequency,
                 replay_memory, n_steps_return=1, fit_params=None, predict_params=None, clip_reward=False,
                 history_length=1, device=None):
        """
        Constructor.

        Args:
            approximator (object): the approximator to use to fit the Q-function;
            approximator_params (dict): parameters of the approximator to build;
            batch_size ([int, Parameter]): the number of samples in a batch;
            target_update_frequency (int): the number of samples collected between each update of the target network;
            replay_memory (ReplayMemory): the replay memory storing the transitions; a
                :class:`PrioritizedReplayMemory` enables prioritized experience replay;
            n_steps_return (int, 1): number of steps used for the n-step return;
            fit_params (dict, None): parameters of the fitting algorithm of the approximator;
            predict_params (dict, None): parameters for the prediction with the approximator;
            clip_reward (bool, False): whether to clip the reward or not;
            history_length (int, 1): number of consecutive observation stacked as policy input;
            device (str, None): device the agent data is stored on, or ``None`` for the default one.

        """
        super().__init__(mdp_info, policy, backend='torch', device=device, history_length=history_length)

        assert policy.backend_name == 'torch', \
            f"DQN-based agents require a torch policy, got a '{policy.backend_name}' one. " \
            f"Build it with backend='torch'."
        self._check_device(policy, 'policy')

        self._fit_params = dict()
        self._predict_params = dict()

        if fit_params is not None:
            self._fit_params.update(fit_params)

        if predict_params is not None:
            self._predict_params.update(predict_params)

        self._batch_size = Parameter.make(batch_size, backend='torch', device=device)
        self._clip_reward = clip_reward
        self._target_update_frequency = target_update_frequency

        self._n_steps_return = n_steps_return
        self._replay_memory = replay_memory
        self._replay_memory.bind(mdp_info, self.info, self.history_manager, n_steps_return)

        if isinstance(self._replay_memory, PrioritizedReplayMemory):
            self._fit = self._fit_prioritized
        else:
            self._fit = self._fit_standard

        self._n_updates = 0

        if device is not None:
            approximator_params.setdefault('device', device)
        self._initialize_regressors(approximator, approximator_params)

        policy.set_q(self.approximator)

        self._add_save_attr(
            _fit_params='pickle',
            _predict_params='pickle',
            _batch_size='mushroom',
            _clip_reward='primitive',
            _target_update_frequency='primitive',
            _n_steps_return='primitive',
            _replay_memory='mushroom',
            _n_updates='primitive',
            approximator='mushroom',
            target_approximator='mushroom'
        )

        self._add_logger_attr('approximator', group='critic')

    def fit(self, dataset):
        dataset = dataset.flatten()
        self._history_manager.update_preprocessors(dataset)
        self._fit(dataset)

        if self._replay_memory.initialized:
            self._n_updates += 1
            if self._n_updates % self._target_update_frequency == 0:
                self._update_target()

        if self._logger:
            self._logger.advance_step()

    def _fit_standard(self, dataset):
        self._replay_memory.add(dataset)
        if self._replay_memory.initialized:
            state, action, reward, next_state, absorbing, *_ = self._replay_memory.get(self._batch_size())

            if self._clip_reward:
                reward = torch.clip(reward, -1, 1)

            with torch.no_grad():
                target = self._compute_target(reward, next_state, absorbing)

            self.approximator.fit(state, action, target, **self._fit_params)

    def _fit_prioritized(self, dataset):
        self._replay_memory.add(dataset)
        if self._replay_memory.initialized:
            batch = self._replay_memory.get(self._batch_size())

            reward = batch.reward
            if self._clip_reward:
                reward = torch.clip(reward, -1, 1)

            with torch.no_grad():
                target = self._compute_target(reward, batch.next_state, batch.absorbing)
                priority = self._compute_priority(batch.state, batch.action, target)

            self._replay_memory.update(priority, batch.idxs)

            self.approximator.fit(batch.state, batch.action, target, weights=batch.weights, **self._fit_params)

    def _initialize_regressors(self, approximator, approximator_params):
        """
        Build the online and target approximators.

        Args:
            approximator (class): the approximator class to instantiate;
            approximator_params (dict): parameters of the approximators to build. Each approximator is built from
                its own deep copy, so the two never share a nested object.

        """
        self.approximator = approximator(**deepcopy(approximator_params))
        self.target_approximator = approximator(**deepcopy(approximator_params))
        self._update_target()

    def _update_target(self):
        """
        Update the target network.

        """
        self.target_approximator.set_weights(self.approximator.get_weights())

    def _compute_target(self, reward, next_state, absorbing):
        """
        Compute the regression target the approximator is fitted on.

        Args:
            reward (torch.Tensor): batch of rewards;
            next_state (torch.Tensor): the states where next action has to be
                evaluated;
            absorbing (torch.Tensor): the absorbing flag for the states in
                ``next_state``.

        Returns:
            The bootstrapped target of each sample of the batch.

        """
        q_next = self._next_q(next_state, absorbing)
        return reward + self.mdp_info.gamma ** self._n_steps_return * q_next

    def _compute_priority(self, state, action, target):
        """
        Compute the priority of the batch samples for a ``PrioritizedReplayMemory``.

        Args:
            state (torch.Tensor): batch of states;
            action (torch.Tensor): batch of actions;
            target (torch.Tensor): batch of regression targets.

        Returns:
            The priority of each sample of the batch.

        """
        return target - self.approximator.predict(state, action, **self._predict_params)

    def _next_q(self, next_state, absorbing):
        """
        Compute the value of the next states, bootstrapped by :meth:`_compute_target`.

        Args:
            next_state (torch.Tensor): the states where next action has to be
                evaluated;
            absorbing (torch.Tensor): the absorbing flag for the states in
                ``next_state``.

        Returns:
            The value of each state in ``next_state``, zero where the state is absorbing.

        """
        raise NotImplementedError

    def _post_load(self, device):
        self._replay_memory.bind(self.mdp_info, self.info, self._history_manager, self._n_steps_return)
        if isinstance(self._replay_memory, PrioritizedReplayMemory):
            self._fit = self._fit_prioritized
        else:
            self._fit = self._fit_standard

        self.policy.set_q(self.approximator)
