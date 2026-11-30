from mushroom_rl.core import DatasetInfo, MushroomObject
from mushroom_rl.core.circular_dataset import CircularDataset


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

        self._mdp_info = None
        self._agent_info = None
        self._history_manager = None
        self._n_steps_return = None
        self._dataset = None

        self._add_save_attr(
            _initial_size='primitive',
            _max_size='primitive',
            _store_policy_state='primitive',
            _mdp_info='none',
            _agent_info='none',
            _history_manager='none',
            _n_steps_return='none',
            _dataset='mushroom!',
        )

    def bind(self, mdp_info, agent_info, history_manager, n_steps_return=1):
        """
        Connect the replay memory to the agent that owns it, allocating the buffer if none is stored.

        Args:
            mdp_info (MDPInfo): information about the MDP;
            agent_info (AgentInfo): information about the agent;
            history_manager (HistoryManager): the history manager of the agent;
            n_steps_return (int, 1): number of steps used for the n-step return.

        """
        assert self._history_manager is None, "The replay memory is already bound to an agent."
        assert agent_info.backend_name in ["numpy", "torch"], \
            f"{agent_info.backend_name} backend currently not supported in the replay memory class."
        assert self._initial_size > mdp_info.n_envs * (n_steps_return - 1), \
            f"The initial size {self._initial_size} leaves no complete {n_steps_return}-step return across " \
            f"{mdp_info.n_envs} environments."
        assert not self._store_policy_state or agent_info.policy_state_shape is not None, \
            "The policy state cannot be stored, as the policy is stateless."

        self._mdp_info = mdp_info
        self._agent_info = agent_info
        self._history_manager = history_manager
        self._n_steps_return = n_steps_return

        if self._dataset is None:
            self.reset()

    def add(self, dataset):
        """
        Add elements to the replay memory.

        Args:
            dataset (Dataset): dataset class elements to add to the replay memory.

        """
        assert self._dataset is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        assert not self._dataset.is_stateful or dataset.is_stateful, \
            "The replay memory is configured to store the policy state, but the dataset does not provide it."

        self._dataset.append_replay_batch(dataset)

    def get(self, n_samples):
        """
        Returns the provided number of states from the replay memory.

        Args:
            n_samples (int): the number of samples to return.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` of the sampled transitions.

        """
        assert self._dataset is not None and self._history_manager is not None, \
            "The replay memory must be bound to an agent first."
        idxs = self._sample_idxs(n_samples)
        return self._assemble_batch(idxs)

    def reset(self):
        """
        Reset the replay memory.

        """
        assert self._agent_info is not None, "The replay memory must be bound to an agent first."
        dataset_info = DatasetInfo.create_replay_memory_info(self._mdp_info, self._agent_info,
                                                             self._store_policy_state)
        self._dataset = CircularDataset(dataset_info, self._max_size)

    @property
    def size(self):
        """
        Returns:
            The number of elements contained in the replay memory.

        """
        assert self._dataset is not None, "The replay memory must be bound to an agent first."
        return self._dataset.size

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
            return self._history_manager.parse_nstep_history(self._dataset, self._mdp_info.gamma, self._n_steps_return,
                                                             anchor_idxs=idxs,
                                                             get_policy_state=self._store_policy_state)
        return self._history_manager.parse_history(self._dataset, anchor_idxs=idxs,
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
        backend = self._dataset.backend
        size = len(self._dataset)
        if self._history_manager.max_reach == 0 and self._n_steps_return == 1:
            return backend.randint(0, size, (n_samples,), device=self._agent_info.device)
        idxs = backend.arange(0, size, device=self._agent_info.device)
        valid = idxs[~self._compute_mask(idxs)]
        return valid[backend.randint(0, len(valid), (n_samples,), device=self._agent_info.device)]

    def _affected_window(self, start, n_written, relinked, orphans):
        """
        Find the buffer positions whose sampling mask can change after a batch was written from ``start``: the newly
        written anchors, their forward n-step window (the ``n-1`` anchors ending in the new batch), the backward
        history reserve that trails the moved write head, for every open episode end the batch continued away
        from the write head the ``n-1`` anchors ending there and, for every stored step whose previous step was
        overwritten, that step and the steps whose history window reaches it. Every other entry keeps its mask.

        Args:
            start (int): the write head before the batch was written;
            n_written (int): the number of rows of the batch;
            relinked (Array): the buffer positions of the open episode ends the batch continued;
            orphans: the buffer positions of the stored steps whose previous step was overwritten.

        Returns:
            The affected buffer positions, or ``None`` when no masking is in use.

        """
        if self._history_manager.max_reach == 0 and self._n_steps_return == 1:
            return None

        backend = self._dataset.backend
        size = len(self._dataset)
        full = self._dataset.full
        history_reserve = self._history_manager.max_reach if full else 0
        window_length = n_written + (self._n_steps_return - 1) + history_reserve
        first = start - (self._n_steps_return - 1)
        if full:
            window = (first + backend.arange(0, window_length, device=self._agent_info.device)) % self._max_size
        else:
            window = backend.arange(max(first, 0), min(first + window_length, size), device=self._agent_info.device)
        if len(relinked) > 0 and self._dataset.links is not None:
            ends = backend.as_array(relinked, device=self._agent_info.device)
            reached = self._dataset.walk_back(ends, self._n_steps_return - 1)[0]
            window = backend.concatenate([window, reached.T.reshape(-1)])
        if len(orphans) > 0 and self._history_manager.max_reach > 0:
            reached = self._dataset.walk_forward(orphans, self._history_manager.max_reach - 1)[0]
            window = backend.concatenate([window, reached.T.reshape(-1)])
        return window

    def _compute_mask(self, anchor_idxs):
        """
        Compute the sampling mask for a batch of anchors: True where the anchor cannot be sampled because its n-step
        window would cross a truncation or the write head, or because its backward history window would cross the write
        head of a full buffer or reach an overwritten step.

        Args:
            anchor_idxs: buffer positions of the anchors to evaluate.

        Returns:
            The boolean mask (True = excluded from sampling) for the given anchors.

        """
        backend = self._dataset.backend
        mask = backend.zeros(len(anchor_idxs), dtype=bool, device=self._agent_info.device)
        ds = self._dataset
        if self._n_steps_return > 1:
            valid = self._history_manager.nstep_valid(ds.absorbing, ds.last, anchor_idxs, self._n_steps_return,
                                                      dataset=ds)
            mask = mask | ~valid
        if self._history_manager.max_reach > 0:
            if ds.links is not None:
                mask = mask | ds.history_cut(anchor_idxs, self._history_manager.max_reach)
            elif ds.full:
                mask = mask | ((anchor_idxs - ds.write_head) % self._max_size < self._history_manager.max_reach)
        return mask
