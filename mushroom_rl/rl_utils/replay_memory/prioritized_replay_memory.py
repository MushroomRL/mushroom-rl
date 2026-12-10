from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.batch import PrioritizedBatch
from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.utils.priority_sampler import PrioritySampler

from mushroom_rl.rl_utils.replay_memory.replay_memory import ReplayMemory


class PrioritizedReplayMemory(ReplayMemory):
    """
    This class implements function to manage a prioritized replay memory as the
    one used in "Prioritized Experience Replay" by Schaul et al., 2015.

    """
    def __init__(self, initial_size, max_size, alpha, beta, epsilon=.01, store_policy_state=False):
        """
        Constructor.

        Args:
            initial_size (int): initial number of elements in the replay memory;
            max_size (int): maximum number of elements that the replay memory can contain;
            alpha (float): prioritization coefficient;
            beta ([float, Parameter]): importance sampling coefficient;
            epsilon (float, .01): small value to avoid zero probabilities;
            store_policy_state (bool, False): whether the policy internal state is stored in the replay memory and
                returned by :meth:`get`.

        """
        self._alpha = alpha
        self._beta = Parameter.make(beta)
        self._epsilon = epsilon
        self._sampler = None

        super().__init__(initial_size, max_size, store_policy_state)

        self._add_save_attr(
            _alpha='primitive',
            _beta='primitive',
            _epsilon='primitive',
            _sampler='mushroom'
        )

    def add(self, dataset, p=None):
        """
        Add elements to the replay memory.

        Args:
            dataset (Dataset): dataset whose transitions will be added to the replay memory;
            p (Array, None): priority of each step of the dataset, shaped like its rewards. When ``None``, each new
                transition is inserted with the current maximum priority (:attr:`max_priority`), so that it is sampled
                at least once before its priority is corrected from its temporal-difference error.

        """
        assert self._buffer is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        assert not self._buffer.is_stateful or dataset.is_stateful, \
            "The replay memory is configured to store the policy state, but the dataset does not provide it."

        if p is not None:
            p_shape = tuple(ArrayBackend.get_array_backend_from(p).shape(p))
            reward_shape = tuple(ArrayBackend.get_array_backend_from(dataset.reward).shape(dataset.reward))
            assert p_shape == reward_shape, f"The priorities have shape {p_shape}, the rewards {reward_shape}."

        if len(dataset) > 0:
            max_priority = self.max_priority
            positions, written, start = self._buffer.append(dataset)
            if p is None:
                p = max_priority * self._buffer.backend.ones(len(positions), device=self._agent_info.device)
            else:
                p = p.reshape(-1)
            if written is not None:
                p = self._buffer.backend.where(written, p, self._sampler.priorities(positions))
            self._sampler.update(positions, p)
            self._sync_sampler_mask(self._affected_window(start, len(positions)))

    def get(self, n_samples):
        """
        Returns the provided number of states from the replay memory.

        Args:
            n_samples (int): the number of samples to return.

        Returns:
            The :class:`~mushroom_rl.core.batch.PrioritizedBatch` of the sampled transitions, holding their buffer
            positions and importance sampling weights.

        """
        assert self._buffer is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        total_priority = self._sampler.total_priority
        idxs, priorities = self._sampler.sample(n_samples)

        importance_sampling_weights = (self.size * priorities / total_priority) ** -self._beta()
        importance_sampling_weights /= importance_sampling_weights.max()

        batch = self._assemble_batch(idxs)

        return PrioritizedBatch.from_batch(batch, idxs=idxs, weights=importance_sampling_weights)

    def reset(self):
        super().reset()
        self._sampler = PrioritySampler(self._max_size, backend=self._agent_info.backend_name,
                                        device=self._agent_info.device)

    def update(self, errors, idxs):
        """
        Update the priority of the sample at the provided index in the dataset.

        Args:
            errors (Array): errors to consider to compute the priorities;
            idxs (Array): buffer positions of the transitions, as returned by :meth:`get`.

        """
        assert self._buffer is not None, "The replay memory must be bound to an agent first."
        self._sampler.update(idxs, self._get_priority(errors))

    @property
    def max_priority(self):
        """
        Returns:
            The maximum value of priority inside the replay memory.

        """
        return self._sampler.max_priority if self.initialized else 1.

    def _sync_sampler_mask(self, window):
        """
        Mirror the sampling mask of ``window`` (see :meth:`_compute_mask`) into the priority sampler.

        Args:
            window: the buffer positions whose mask changed (see :meth:`_affected_window`), or ``None`` when no masking
                is in use.

        """
        if window is not None:
            self._sampler.set_mask(window, self._compute_mask(window))

    def _get_priority(self, error):
        return (abs(error) + self._epsilon) ** self._alpha
