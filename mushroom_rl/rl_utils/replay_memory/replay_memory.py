from mushroom_rl.core import MushroomObject
from mushroom_rl.core.circular_buffer import CircularBuffer


class ReplayMemory(MushroomObject):
    """
    This class implements function to manage a replay memory as the one used in
    "Human-Level Control Through Deep Reinforcement Learning" by Mnih V. et al..

    """
    def __init__(self, initial_size, max_size, store_policy_state=False):
        """
        Constructor.

        Args:
            initial_size (int): initial size of the replay buffer;
            max_size (int): maximum size of the replay buffer;
            store_policy_state (bool, False): whether the policy internal state is stored in the replay memory and
                returned by :meth:`get`. When ``False``, no policy-state buffer is allocated and the policy state of
                the added datasets is dropped; a stateless algorithm should leave it ``False`` even if its policy is
                stateful.

        """
        self._initial_size = initial_size
        self._max_size = max_size
        self._store_policy_state = store_policy_state

        self._env_info = None
        self._agent_info = None
        self._history_manager = None
        self._n_steps_return = None
        self._buffer = None

        self._add_save_attr(
            _initial_size='primitive',
            _max_size='primitive',
            _store_policy_state='primitive',
            _env_info='none',
            _agent_info='none',
            _history_manager='none',
            _n_steps_return='none',
            _buffer='mushroom!',
        )

    def bind(self, env_info, agent_info, history_manager, n_steps_return=1):
        """
        Connect the replay memory to the agent that owns it, allocating the buffer if none is stored.

        Args:
            env_info (EnvInfo): information about the environment;
            agent_info (AgentInfo): information about the agent;
            history_manager (HistoryManager): the history manager of the agent;
            n_steps_return (int, 1): number of steps used for the n-step return.

        """
        assert self._history_manager is None, "The replay memory is already bound to an agent."
        assert agent_info.backend_name in ["numpy", "torch"], \
            f"{agent_info.backend_name} backend currently not supported in the replay memory class."
        assert self._initial_size > env_info.n_envs * (n_steps_return - 1), \
            f"The initial size {self._initial_size} leaves no complete {n_steps_return}-step return across " \
            f"{env_info.n_envs} environments."
        assert not self._store_policy_state or agent_info.policy_state_shape is not None, \
            "The policy state cannot be stored, as the policy is stateless."

        self._env_info = env_info
        self._agent_info = agent_info
        self._history_manager = history_manager
        self._n_steps_return = n_steps_return

        if self._buffer is None:
            self.reset()

    def add(self, dataset):
        """
        Add elements to the replay memory.

        Args:
            dataset (Dataset): dataset class elements to add to the replay memory.

        """
        assert self._buffer is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        assert not self._buffer.is_stateful or dataset.is_stateful, \
            "The replay memory is configured to store the policy state, but the dataset does not provide it."

        self._buffer.append(dataset)

    def get(self, n_samples):
        """
        Returns the provided number of states from the replay memory.

        Args:
            n_samples (int): the number of samples to return.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` of the sampled transitions.

        """
        assert self._buffer is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        idxs = self._sample_idxs(n_samples)
        return self._assemble_batch(idxs)

    def reset(self):
        """
        Reset the replay memory.

        """
        assert self._agent_info is not None, "The replay memory must be bound to an agent first."
        self._buffer = CircularBuffer.generate(self._env_info, self._agent_info, self._max_size,
                                               self._store_policy_state)

    @property
    def size(self):
        """
        Returns:
            The number of elements contained in the replay memory.

        """
        assert self._buffer is not None, "The replay memory must be bound to an agent first."
        return self._buffer.size

    @property
    def initialized(self):
        """
        Returns:
            Whether the replay memory has reached the number of elements that allows it to be used.

        """
        return self.size >= self._initial_size

    def _assemble_batch(self, idxs):
        """
        Read the transitions at the given buffer indices and assemble the batch. When a history is used the stacked
        observation windows are rebuilt from the buffer. The policy states are included when stored.

        Args:
            idxs: the buffer indices of the transitions to read.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` of the transitions.

        """
        if self._n_steps_return > 1:
            return self._history_manager.parse_nstep_history(self._buffer, self._env_info.gamma, self._n_steps_return,
                                                             anchor_idxs=idxs,
                                                             get_policy_state=self._store_policy_state)
        return self._history_manager.parse_history(self._buffer, anchor_idxs=idxs,
                                                   get_policy_state=self._store_policy_state)

    def _sample_idxs(self, n_samples):
        """
        Sample buffer indices to read, drawing uniformly among the anchors that can be sampled, i.e. those whose
        stacked observation window can be rebuilt and whose n-step return can be completed (see :meth:`_compute_mask`).

        Args:
            n_samples (int): the number of indices to sample.

        Returns:
            The sampled buffer indices.

        """
        backend = self._buffer.backend
        if self._n_steps_return == 1:
            idxs = self._buffer.sample(n_samples, device=self._agent_info.device,
                                       n_hops=self._history_manager.max_reach)
            if idxs is not None:
                return idxs
        idxs = backend.arange(0, self._buffer.size, device=self._agent_info.device)
        valid = idxs[~self._compute_mask(idxs)]
        return valid[backend.randint(0, len(valid), (n_samples,), device=self._agent_info.device)]

    def _affected_window(self, start, n_written):
        """
        Find the buffer positions whose sampling mask can change after a batch was written from ``start``: the newly
        written positions, their forward n-step window (the ``n-1`` steps ending in the new batch) and the backward
        history reserve that trails the moved write head. Every other entry keeps its mask.

        Args:
            start (int): the first position written;
            n_written (int): the number of positions written.

        Returns:
            The affected buffer positions, or ``None`` when no masking is in use.

        """
        buf = self._buffer
        if self._history_manager.max_reach == 0 and self._n_steps_return == 1 and buf.stride == 1:
            return None

        backend = buf.backend
        history_reserve = self._history_manager.max_reach * buf.stride if buf.full else 0
        window_length = n_written + (self._n_steps_return - 1) * buf.stride + history_reserve
        first = start - (self._n_steps_return - 1) * buf.stride
        if buf.full:
            return (first + backend.arange(0, window_length, device=self._agent_info.device)) % buf.max_size
        return backend.arange(max(first, 0), min(first + window_length, buf.size), device=self._agent_info.device)

    def _compute_mask(self, anchor_idxs):
        """
        Compute the sampling mask for a batch of anchors: True where the anchor holds no step, where its n-step window
        would cross a truncation or the write head, or where its backward history window would cross the write head of
        a full buffer.

        Args:
            anchor_idxs: buffer positions of the anchors to evaluate.

        Returns:
            The boolean mask (True = excluded from sampling) for the given anchors.

        """
        backend = self._buffer.backend
        mask = backend.zeros(len(anchor_idxs), dtype=bool, device=self._agent_info.device)
        buf = self._buffer
        if self._n_steps_return > 1:
            valid = self._history_manager.nstep_valid(buf.absorbing, buf.last, anchor_idxs, self._n_steps_return,
                                                      dataset=buf)
            mask = mask | ~valid
        if self._history_manager.max_reach > 0 and buf.full:
            mask = mask | ((anchor_idxs - buf.write_head) % buf.max_size < self._history_manager.max_reach * buf.stride)
        return mask | ~buf.is_valid_position(anchor_idxs)
