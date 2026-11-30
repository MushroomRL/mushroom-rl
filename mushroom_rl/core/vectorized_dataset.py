from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.dataset import Dataset
from mushroom_rl.core.dataset_info import DatasetInfo

from ._impl.containers import Container
from ._impl.layout import EpisodeLayout, CodedLayout
from ._impl.history_state import GridHistoryState


class VectorizedDataset(Dataset):
    """
    :class:`Dataset` variant for data collected from several environments in parallel. Each step stores a batch
    of transitions together with a boolean ``mask`` marking which environments were active.

    """
    def __init__(self, dataset_info, n_steps=None, n_episodes=None, core_counts_episodes=False):
        super().__init__(dataset_info, n_steps, n_episodes, core_counts_episodes)

        env_backend = self._dataset_info.env_backend
        mask_shape = self._base_shape if self._base_shape is not None else ()
        self._mask_data = Container.create(dataset_info.env_backend_name, [mask_shape],
                                           [env_backend.to_backend_dtype(bool)],
                                           dataset_info.env_device, self._data.n_envs)
        self._tail_open = env_backend.zeros(self._data.n_envs, dtype=bool, device=dataset_info.env_device)
        self._consumed = False
        self._mask_shared = False
        self._n_steps = 0
        self._last_row_steps = 0
        self._history_state = GridHistoryState(self._data.n_envs, dataset_info.agent_backend_name,
                                               dataset_info.agent_device)

    def __add__(self, other):
        if len(other) == 0:
            return self.copy()
        if len(self) == 0:
            return other.copy()
        assert self._consumed and other._consumed, "Only vectorized datasets returned by consume can be joined."
        assert self._data.n_envs == other._data.n_envs, \
            "Only vectorized datasets of the same number of environments can be joined: flatten them first."

        result = self.create_raw_instance(self._dataset_info)

        result._extras = self._extras + other._extras
        result._data = self._data + other._data
        result._agent_data = (self._agent_data + other._agent_data) if self._agent_data is not None else None
        result._layout = self._layout.join_rows(other._layout)
        result._mask_data = self._mask_data + other._mask_data
        result._history_state = self._history_state.copy()
        result._tail_open = self._dataset_info.env_backend.copy(self._tail_open)
        result._consumed = True
        result._n_steps = self.n_steps + other.n_steps

        return result

    def append(self, step, info):
        raise RuntimeError("Trying to use append on a vectorized dataset")

    def append_batch(self, other):
        """
        Append the steps of another vectorized dataset in place; nothing is appended for an empty dataset.

        Args:
            other (VectorizedDataset): dataset whose steps will be appended.

        Raises:
            AssertionError: if a dataset is not returned by :meth:`consume`, unless it is empty, or if the two
            datasets hold a different number of environments.

        """
        if len(other) > 0:
            assert other._consumed and (self._consumed or len(self) == 0), \
                "Only vectorized datasets returned by consume can be joined."
            assert self._data.n_envs == other._data.n_envs, \
                "Only vectorized datasets of the same number of environments can be joined: flatten them first."
            n_steps = self.n_steps + other.n_steps
            if len(self) == 0:
                self._history_state = other._history_state.copy()
            self._append_rows(other)
            self._mask_data.append_batch(other._mask_data)
            self._consumed = True
            self._n_steps = n_steps

    def reserve(self, capacity):
        super().reserve(capacity)
        self._mask_data.reserve(capacity)

    def append_vectorized(self, step, info, mask, n_active=None):
        """
        Append one step of a batch of parallel environments.

        Args:
            step (tuple): the batched transition, one entry per environment field (plus the policy state fields
                when the agent is stateful);
            info (dict): the batched step info;
            mask (Array): boolean mask selecting the environments that are currently active;
            n_active (int, None): number of active environments in ``mask``, counted from ``mask`` when ``None``.

        """
        if n_active is None:
            n_active = int(self._dataset_info.env_backend.as_array(mask, device=self._dataset_info.env_device).sum())

        self._n_steps = self.n_steps + n_active
        self._last_row_steps = n_active
        self._store_step(step)
        self._mask_data.append(mask)
        if self._dataset_info.env_backend_name == 'list':
            self._layout.append(self._dataset_info.env_backend.zeros(self._data.n_envs, dtype=self._boundary_dtype()))
        else:
            self._layout.append(int(EpisodeLayout.Boundary.NONE))
        self._extras.append_step(info)

    def append_theta_vectorized(self, theta, mask):
        """
        Append the policy parameters of the active environments to their per-environment ``theta`` lists.

        Args:
            theta (Array): the policy parameters, one entry per environment;
            mask (Array): boolean mask selecting the environments that are currently active.

        """
        self._extras.append_theta_vectorized(theta, mask)

    def consume(self, n_steps=None):
        """
        Split off the first ``n_steps`` active steps in collection (row-major) order, or every active step when
        ``n_steps`` is ``None``: they are marked inactive in this dataset's mask so that only the leftover remains
        active.

        Args:
            n_steps (int, None): number of steps to split off, at least the number of environments.

        Returns:
            A vectorized dataset sharing this one's data and holding only the steps split off.

        Raises:
            AssertionError: if this dataset was itself returned by :meth:`consume`.

        """
        assert not self._consumed, "The steps of a consumed dataset are already split off."
        assert n_steps is None or n_steps >= self._data.n_envs, \
            f"Cannot split off {n_steps} steps from {self._data.n_envs} environments."
        n_available = self.n_steps
        n_steps = n_available if n_steps is None else n_steps
        assert 0 <= n_steps <= n_available

        mask = self.mask > 0
        flags = ArrayBackend.get_array_backend_from(mask)
        rank = flags.cumsum(mask.reshape(-1)).reshape(mask.shape)
        consumed_mask = mask & (rank <= n_steps)
        leftover_mask = mask & (rank > n_steps)
        if self._mask_shared:
            self._mask_data = self._mask_data.get_view(slice(None), copy=True)
            self._mask_shared = False
        mask_column = self._mask_data.column()
        if isinstance(mask_column, list):
            mask_column[:] = list(leftover_mask)
        else:
            mask_column[:] = leftover_mask

        self._mark_heads(consumed_mask)

        view = self.create_raw_instance(self._dataset_info)
        view._extras = self._extras
        view._data = self._data
        view._agent_data = self._agent_data
        view._layout = self._layout
        view._history_state = self._history_state
        view._mask_data = self._allocate_mask(consumed_mask)
        view._tail_open = self._tail_open
        view._consumed = True
        view._n_steps = n_steps
        self._n_steps = n_available - n_steps

        return view

    def clear(self, keep_leftovers=False, history_context=None):
        """
        Clear the dataset. By default, the whole dataset is wiped. With ``keep_leftovers=True`` the steps still
        active after a :meth:`consume` (the leftover the fit did not consume) are compacted to the front and
        kept, so the next fit starts with them.

        Args:
            keep_leftovers (bool, False): whether to keep the leftover steps instead of wiping everything;
            history_context (HistoryContext, None): the history stream content around the most recent step; the
                first row of every environment in the next flat dataset that continues the cleared rows gets its
                window rebuilt from it.

        Returns:
            The number of steps kept.

        """
        backend = self._dataset_info.env_backend
        if keep_leftovers:
            n_carry = self.n_steps

            if n_carry > 0:
                if self._last_row_steps is not None and n_carry <= self._last_row_steps:
                    split_row = len(self) - 1
                    self._last_row_steps = n_carry
                else:
                    row_active = backend.sum(self.mask, dim=1)
                    split_row = len(row_active) - int((row_active > 0).sum().item())
                    self._last_row_steps = None
                self._data.compact(split_row)
                if self._agent_data is not None:
                    self._agent_data.compact(split_row)
                self._mask_data.compact(split_row)
                self._layout.compact(split_row)
                self._extras.keep_from(split_row)
                self._history_state.reset(history_context, self.mask[0], backend)
                self._n_steps = n_carry

                return n_carry

        self._clear_rows()
        self._layout.clear()
        self._mask_data.clear()
        self._history_state.reset(history_context, backend.zeros(self._data.n_envs, dtype=bool,
                                                                 device=self._dataset_info.env_device), backend)
        self._n_steps = 0
        self._last_row_steps = 0

        return 0

    def flatten(self, n_steps=None):
        """
        Turn the padded per-environment data into a flat :class:`Dataset`, dropping the inactive entries via the
        mask and concatenating the environments end to end. A dataset returned by :meth:`consume` is flattened as
        it is; otherwise the first ``n_steps`` active steps are split off first, as :meth:`consume` does, or every
        active step when ``n_steps`` is ``None``.

        Args:
            n_steps (int, None): number of steps to split off, at least the number of environments.

        Returns:
            A flat :class:`Dataset`.

        """
        if self._consumed:
            assert n_steps is None, "The steps of a consumed dataset are already split off."
            return self._flatten()
        return self.consume(n_steps)._flatten()

    def get_view(self, index, copy=False):
        dataset = self._view_rows(index, copy, self._layout.view(index))
        dataset._mask_data = self._mask_data.get_view(index, copy)
        dataset._mask_shared = not copy
        dataset._tail_open = self._dataset_info.env_backend.zeros(self._data.n_envs, dtype=bool,
                                                                  device=self._dataset_info.env_device)
        dataset._consumed = self._consumed
        dataset._n_steps = None
        dataset._mark_heads(dataset.mask)
        return dataset

    def compute_J(self, gamma=1., skip_incomplete=True):
        layout, last, reward = self._flat_episodes(self.reward)
        reward = self._dataset_info.env_backend.as_array(reward, device=self._dataset_info.env_device)
        return self._episode_returns(layout.segment_ends(last), reward, last, gamma, skip_incomplete)

    def get_init_states(self):
        layout, last, state = self._flat_episodes(self.state)
        positions, is_episode_start = layout.segment_starts(last)
        x_0 = [state[i] for i in ArrayBackend.convert(positions[is_episode_start], to='list')]
        return self._dataset_info.env_backend.from_list(x_0, device=self._dataset_info.env_device)

    def parse(self, to=None, device=None, get_policy_state=False):
        """
        Not supported on a vectorized dataset: parse the flat dataset returned by :meth:`flatten`.

        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized dataset cannot be parsed: parse the flat dataset returned by "
                                  "flatten().")

    def item(self):
        """
        Not supported on a vectorized dataset: a single step needs the dataset of a single environment.

        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("item() is not supported with more than one environment.")

    def to_backend(self, backend, device=None):
        """
        Return this dataset converted to the given backend. The converted dataset may share memory with this one.

        Args:
            backend (str): target backend (``'numpy'``, ``'torch'``, or ``'list'``);
            device (str, None): device the converted dataset is placed on, or ``None`` for the default one.

        Returns:
            A new VectorizedDataset in the requested backend, or ``self`` if the backend and the device already match.

        Raises:
            NotImplementedError: if converting to ``'list'`` a dataset holding policy states or history entries.

        """
        if self._same_backend(self._dataset_info.env_backend, self._dataset_info.env_device, backend, device) \
                and self._same_backend(self._dataset_info.agent_backend, self._dataset_info.agent_device,
                                       backend, device):
            return self
        if backend == 'list' and (self.is_stateful or len(self._history_state) > 0):
            raise NotImplementedError("Converting policy states or history entries to the list backend is not "
                                      "currently supported.")
        n_envs = self._data.n_envs
        env_arrays = self._convert(self.state, self.action, self.reward, self.next_state, self.absorbing, self.last,
                                   self.mask, self._tail_open, to=backend, device=device)

        dataset_info = DatasetInfo(backend, backend, device, device, self._dataset_info.horizon,
                                   self._dataset_info.gamma, self._dataset_info.state_shape,
                                   self._infer_dtype(env_arrays[0]), self._dataset_info.action_shape,
                                   self._infer_dtype(env_arrays[1]), self._dataset_info.policy_state_shape,
                                   n_envs=n_envs)

        result = self.create_raw_instance(dataset_info)
        result._extras = self._extras.to_backend(backend, device)
        result._data = Container.from_array(env_arrays[:6], device=device, backend=backend, n_envs=n_envs)
        if self.is_stateful:
            agent_arrays = self._convert(*self._agent_policy_state(), to=backend,
                                         backend=self._dataset_info.agent_backend, device=device)
            result._agent_data = Container.from_array(agent_arrays, device=device, backend=backend, n_envs=n_envs)
        result._layout = self._layout.to_backend(backend, device)
        result._history_state = self._history_state.to_backend(backend, device)
        result._mask_data = Container.from_array([env_arrays[6]], device=device, backend=backend, n_envs=n_envs)
        result._mask_shared = True
        result._tail_open = ArrayBackend.get_array_backend(backend).copy(env_arrays[7])
        result._consumed = self._consumed
        result._n_steps = self._n_steps

        return result

    @classmethod
    def create_raw_instance(cls, dataset_info=None):
        new_dataset = super().create_raw_instance(dataset_info)

        new_dataset._mask_data = None
        new_dataset._mask_shared = False
        new_dataset._tail_open = None
        new_dataset._consumed = False
        new_dataset._n_steps = None
        new_dataset._last_row_steps = None

        return new_dataset

    @property
    def capacity(self):
        capacity = super().capacity
        if capacity is None:
            return None
        return min(capacity, self._mask_data.capacity)

    @property
    def mask(self):
        """
        Boolean mask marking, for every stored step, which environments were active.

        """
        if len(self) == 0:
            return self._dataset_info.env_backend.zeros(0, self._data.n_envs, dtype=bool,
                                                        device=self._dataset_info.env_device)
        return self._dataset_info.env_backend.convert_mask(self._mask_data.column(),
                                                           device=self._dataset_info.env_device)

    @property
    def n_episodes(self):
        return ((self._last_array() > 0) & (self.mask > 0)).sum()

    @property
    def episodes_length(self):
        layout, last = self._flat_episodes()
        return self._episodes_length(layout.segment_ends(last), last)

    @property
    def n_steps(self):
        """
        Returns:
            The number of valid steps stored in the dataset, i.e. the active entries of :attr:`mask`.

        """
        if self._n_steps is None or self._mask_shared:
            self._n_steps = int(self._dataset_info.env_backend.as_array(
                self.mask, device=self._dataset_info.env_device).sum())
        return self._n_steps

    def _create_layout(self, dataset_info, n_steps, n_envs):
        boundary_shape = self._base_shape if self._base_shape is not None else ()
        return CodedLayout(dataset_info.env_backend_name, boundary_shape, dataset_info.env_device, n_envs)

    def _flat_boundary(self, mask):
        """
        Returns:
            The boundary codes of the active steps in :meth:`flatten` order, the environment of each of them and
            whether each one follows a step of the same environment.

        """
        flags = ArrayBackend.get_array_backend_from(mask)
        device = self._dataset_info.env_device
        boundary = flags.as_array(self._dataset_info.env_backend.pack_padded_sequence(self._layout.array(), mask),
                                  device=device)
        counts = flags.sum(mask, dim=0)
        env_of_row = flags.repeat(flags.arange(0, len(counts), device=device), counts)
        same_env = env_of_row[1:] == env_of_row[:-1]
        continuing = boundary[1:] & int(EpisodeLayout.Boundary.CONTINUING) > 0
        boundary[1:][continuing & same_env] = int(EpisodeLayout.Boundary.NONE)
        return boundary, env_of_row, same_env

    def _flat_episodes(self, *arrays):
        """
        Returns:
            The boundary layout and the ``last`` flags of the active steps in :meth:`flatten` order, followed by
            each of the given arrays restricted to them in the same order, as packed by the environment backend.

        """
        env_backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device
        if len(self) == 0:
            flat = self._flatten()
            return (flat._layout, flat._last_array(), *(env_backend.zeros(0, device=device) for _ in arrays))
        mask = self.mask
        boundary = self._flat_boundary(mask)[0]
        layout = CodedLayout.from_array(boundary, self._dataset_info.env_backend_name, device)
        last = env_backend.as_array(env_backend.pack_padded_sequence(self._last_array(), mask), device=device)
        return (layout, last, *(env_backend.pack_padded_sequence(array, mask) for array in arrays))

    def _agent_policy_state(self):
        policy_state, policy_next_state = self.policy_state, self.policy_next_state
        if self._dataset_info.env_backend_name == 'list':
            agent_backend = self._dataset_info.agent_backend
            agent_device = self._dataset_info.agent_device
            policy_state = agent_backend.from_list(policy_state, device=agent_device)
            policy_next_state = agent_backend.from_list(policy_next_state, device=agent_device)
        return policy_state, policy_next_state

    def _last_array(self):
        if len(self) == 0:
            return self._dataset_info.env_backend.zeros(0, self._data.n_envs, dtype=bool,
                                                        device=self._dataset_info.env_device)
        return super()._last_array()

    def _allocate_mask(self, mask):
        rows = Container.from_array([mask], device=self._dataset_info.env_device,
                                    backend=self._dataset_info.env_backend_name)
        capacity = self._data.capacity
        if capacity is None:
            return rows
        container = Container.create(self._dataset_info.env_backend_name, [(capacity,) + tuple(mask.shape[1:])],
                                     [self._dataset_info.env_backend.to_backend_dtype(bool)],
                                     self._dataset_info.env_device, self._data.n_envs)
        container.append_batch(rows)
        return container

    def _mark_heads(self, consumed_mask):
        n_rows = len(consumed_mask)
        if n_rows > 0:
            flags = ArrayBackend.get_array_backend_from(consumed_mask)
            device = self._dataset_info.env_device
            active = flags.sum(consumed_mask, dim=0) > 0
            steps = flags.expand_dims(flags.arange(0, n_rows, device=device), 1)
            first_row = flags.clip(flags.min(flags.where(consumed_mask, steps, n_rows), dim=0), 0, n_rows - 1)
            last_row = flags.clip(flags.max(flags.where(consumed_mask, steps, -1), dim=0), 0, n_rows - 1)
            envs = flags.arange(0, len(active), device=device)
            kinds = flags.zeros(len(active), dtype=self._boundary_dtype(), device=device)
            kinds[:] = int(EpisodeLayout.Boundary.FRESH)
            kinds = flags.where(self._tail_open, int(EpisodeLayout.Boundary.CONTINUING), kinds)

            column = self._layout.column()
            if isinstance(column, list):
                grid = flags.as_array(column, device=device)
                grid[first_row, envs] = flags.where(active, kinds, grid[first_row, envs])
                column[:] = list(grid)
            else:
                column[first_row, envs] = flags.where(active, kinds, column[first_row, envs])

            tail_open = ~(self._last_array()[last_row, envs] > 0)
            self._tail_open[:] = flags.where(active, tail_open, self._tail_open)

    def _flatten(self):
        if len(self) == 0:
            return Dataset(self._dataset_info.flat(), n_steps=0)

        mask = self.mask
        env_backend = self._dataset_info.env_backend
        agent_backend = self._dataset_info.agent_backend
        device = self._dataset_info.env_device

        states = env_backend.pack_padded_sequence(self.state, mask)
        actions = env_backend.pack_padded_sequence(self.action, mask)
        rewards = env_backend.pack_padded_sequence(self.reward, mask)
        next_states = env_backend.pack_padded_sequence(self.next_state, mask)
        absorbings = env_backend.pack_padded_sequence(self.absorbing, mask)
        lasts = env_backend.pack_padded_sequence(self._last_array(), mask)

        flags = ArrayBackend.get_array_backend_from(mask)
        boundary, env_of_row, same_env = self._flat_boundary(mask)
        env_end = flags.concatenate([~same_env, flags.ones(1, dtype=bool, device=device)])
        open_end = env_end & ~(flags.as_array(lasts, device=device) > 0)
        open_heads = flags.where(boundary & int(EpisodeLayout.Boundary.CONTINUING) > 0)[0]
        open_tails = flags.where(open_end)[0]

        policy_state = None
        policy_next_state = None

        if self.is_stateful:
            policy_mask = agent_backend.convert_mask(mask, backend=env_backend, device=self._dataset_info.agent_device)
            policy_state, policy_next_state = self._agent_policy_state()
            policy_state = agent_backend.pack_padded_sequence(policy_state, policy_mask)
            policy_next_state = agent_backend.pack_padded_sequence(policy_next_state, policy_mask)

        flat_extras = self._extras.flatten(mask)

        layout = CodedLayout.from_array(boundary, self._dataset_info.env_backend_name, device, open_heads=open_heads,
                                        open_tails=open_tails)
        flat = Dataset._from_components(states, actions, rewards, next_states, absorbings, lasts, layout,
                                        policy_state=policy_state, policy_next_state=policy_next_state,
                                        extras=flat_extras, horizon=self._dataset_info.horizon,
                                        gamma=self._dataset_info.gamma,
                                        backend=self._dataset_info.env_backend_name,
                                        policy_backend=self._dataset_info.agent_backend_name,
                                        device=device,
                                        agent_device=self._dataset_info.agent_device)
        positions, is_episode_start = flat._segment_starts(flat._last_array())
        flat._history_state = self._history_state.emit(positions, env_of_row[positions], is_episode_start, flags)

        return flat

    def _add_all_save_attr(self):
        super()._add_all_save_attr()
        serialization = self._dataset_info.env_backend.get_backend_serialization() \
            if self._dataset_info is not None else 'pickle'
        self._add_save_attr(
            _mask_data='mushroom',
            _tail_open=serialization,
            _consumed='primitive',
            _mask_shared='primitive',
            _n_steps='primitive',
            _last_row_steps='primitive'
        )
