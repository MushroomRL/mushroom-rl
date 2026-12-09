import math

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.batch import Batch
from mushroom_rl.core.dataset import Dataset
from mushroom_rl.core.databuffer_info import DataBufferInfo

from ._impl.containers import Container
from ._impl.layout import EpisodeLayout, CodedLayout, GridLayout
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
        self._mask_shared = False
        self._data_shared = False
        self._n_steps = 0
        self._last_row_steps = 0
        self._stream = True
        self._history_state = GridHistoryState(self._data.n_envs, dataset_info.agent_backend_name,
                                               dataset_info.agent_device)

    def __add__(self, other):
        if len(other) == 0:
            return self.copy()
        if len(self) == 0:
            return other.copy()
        assert self._data.n_envs == other._data.n_envs, \
            "Only vectorized datasets of the same number of environments can be joined: flatten them first."

        result = self.create_raw_instance(self._dataset_info)

        result._extras = self._extras + other._extras
        result._data = self._data + other._data
        result._agent_data = (self._agent_data + other._agent_data) if self._agent_data is not None else None
        result._layout = self._layout.join_rows(other._layout, self.mask, other.mask)
        result._mask_data = self._mask_data + other._mask_data
        result._history_state = self._history_state.copy()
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
            AssertionError: if the two datasets hold a different number of environments.

        """
        if len(other) > 0:
            assert self._data.n_envs == other._data.n_envs, \
                "Only vectorized datasets of the same number of environments can be joined: flatten them first."
            self._own_data()
            n_steps = self.n_steps + other.n_steps
            mask = self.mask
            if len(self) == 0:
                self._history_state = other._history_state.copy()
            self._data.append_batch(other._data)
            if self._agent_data is not None:
                self._agent_data.append_batch(other._agent_data)
            self._layout = self._layout.append_rows(other._layout, mask, other.mask)
            self._mask_data.append_batch(other._mask_data)
            self._n_steps = n_steps
            self._last_row_steps = other._last_row_steps

    def reserve(self, capacity):
        self._own_data()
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
            active = self._dataset_info.env_backend.as_array(mask, device=self._dataset_info.env_device)
            assert not active[self._data.n_envs:].any(), "The mask selects environments the dataset does not store."
            n_active = int(active.sum())

        self._own_data()
        self._n_steps = self.n_steps + n_active
        self._last_row_steps = n_active
        self._store_step(step)
        self._mask_data.append(mask)
        self._layout.append(n_active == self._data.n_envs)
        self._extras.append_step(info)

    def append_theta_vectorized(self, theta, mask, n_reset=None):
        """
        Append the policy parameters of the active environments to their per-environment ``theta`` lists.

        Args:
            theta (Array): the policy parameters, one entry per environment;
            mask (Array): boolean mask selecting the environments that are currently active;
            n_reset (int, None): number of environments selected by ``mask``, counted from ``mask`` when ``None``.

        """
        self._extras.append_theta_vectorized(theta, mask, n_reset)

    def consume(self, n_steps=None):
        """
        Split off the first ``n_steps`` active steps in collection (row-major) order, or every active step when
        ``n_steps`` is ``None``: they are marked inactive in this dataset's mask so that only the leftover remains
        active. Only a dataset built by the constructor can be consumed, not its views, joins, conversions or consumed
        steps.

        Args:
            n_steps (int, None): number of steps to split off, at least the number of environments.

        Returns:
            A vectorized dataset sharing this one's data and holding only the steps split off.

        Raises:
            AssertionError: if the dataset cannot be consumed.

        """
        assert self._stream, "Only a dataset built by the constructor can be consumed."
        assert n_steps is None or n_steps >= self._data.n_envs, \
            f"Cannot split off {n_steps} steps from {self._data.n_envs} environments."
        n_available = self.n_steps
        n_steps = n_available if n_steps is None else n_steps
        assert 0 <= n_steps <= n_available
        n_left = n_available - n_steps

        mask = self.mask > 0
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        rank = mask_backend.cumsum(mask.reshape(-1)).reshape(mask.shape)
        consumed_mask = mask & (rank <= n_steps)
        leftover_mask = mask & (rank > n_steps)
        mask_column = self._mask_data.column()
        if isinstance(mask_column, list):
            mask_column[:] = list(leftover_mask)
        else:
            mask_column[:] = leftover_mask

        view = self.create_raw_instance(self._dataset_info)
        leftover_in_last_row = self._last_row_steps is not None and n_left <= self._last_row_steps
        if leftover_in_last_row:
            n_rows, open_row = None, n_left > 0
            view._extras = self._extras
            view._data = self._data
            view._agent_data = self._agent_data
            view_mask = consumed_mask
        else:
            n_rows, open_row = self._split_row(mask, n_steps)
            view._extras = self._extras.get_view(slice(0, n_rows), keep_episodes=True)
            view._data = self._first_rows(self._data, n_rows)
            view._agent_data = self._first_rows(self._agent_data, n_rows) if self._agent_data is not None else None
            view_mask = consumed_mask[:n_rows]
        view._data_shared = True
        view._layout = self._layout.split(open_row, n_rows)
        view._history_state = self._history_state
        view._mask_data = self._allocate_mask(view_mask)
        view._n_steps = n_steps

        self._layout.advance_head(consumed_mask, self._last_array())
        self._n_steps = n_available - n_steps

        return view

    def clear(self, history_context=None, keep_leftovers=False):
        """
        Clear the dataset. By default, the whole dataset is wiped. With ``keep_leftovers=True`` the steps still
        active after a :meth:`consume` (the leftover the fit did not consume) are compacted to the front and
        kept, so the next fit starts with them.

        Args:
            history_context (HistoryContext, None): the history stream content around the most recent step; the
                first row of every environment in the next flat dataset that continues the cleared rows gets its
                window rebuilt from it;
            keep_leftovers (bool, False): whether to keep the leftover steps instead of wiping everything.

        Returns:
            The number of steps kept.

        Raises:
            AssertionError: if ``keep_leftovers`` is set on a dataset that cannot be consumed.

        """
        backend = self._dataset_info.env_backend
        if keep_leftovers:
            assert self._stream, "Only a dataset built by the constructor can keep its leftovers."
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

    def flatten(self):
        """
        Turn the padded per-environment data into a flat :class:`Dataset`, dropping the inactive entries via the
        mask and concatenating the environments end to end.

        Returns:
            A flat :class:`Dataset`.

        """
        return self._flatten()

    def get_view(self, index, copy=False):
        dataset = self._view_rows(index, copy, self._layout.view(index, self._last_array()))
        dataset._mask_data = self._mask_data.get_view(index, copy)
        dataset._mask_shared = not copy
        dataset._n_steps = None
        return dataset

    def walk_back(self, anchors, n_hops, last=None):
        """
        Walk back from each anchor along the steps of its environment.

        Args:
            anchors (Array): the starting cell of each walk, ``row * n_envs + env``;
            n_hops (int): the number of steps to walk;
            last (None): the ``last`` flags of the steps; by default the ones of this dataset.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the cell
            reached after ``k`` steps, column 0 the anchor, and whether that step is stored. A missing step holds the
            last cell reached.

        """
        last = self._last_array() if last is None else last
        return self._layout.walk_back(last.reshape(-1), self.mask.reshape(-1), anchors, n_hops)

    def walk_forward(self, anchors, n_hops, last=None):
        """
        Walk forward from each anchor along the steps of its environment.

        Args:
            anchors (Array): the starting cell of each walk, ``row * n_envs + env``;
            n_hops (int): the number of steps to walk;
            last (None): the ``last`` flags of the steps, as in :meth:`walk_back`.

        Returns:
            The ``(positions, valid)`` arrays, as in :meth:`walk_back`.

        """
        last = self._last_array() if last is None else last
        return self._layout.walk_forward(last.reshape(-1), self.mask.reshape(-1), anchors, n_hops)

    def select_first_episodes(self, n_episodes):
        """
        Return the first ``n_episodes`` complete episodes, in :meth:`flatten` order.

        Args:
            n_episodes (int): the number of episodes to pick from the dataset.

        Returns:
            A vectorized dataset sharing this one's data and holding only the steps of the selected episodes.

        Raises:
            IndexError: if the dataset holds fewer than ``n_episodes`` complete episodes.

        """
        assert n_episodes > 0, 'Number of episodes must be greater than zero.'

        mask = self.mask > 0
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        device = self._dataset_info.env_device
        layout, last = self._flat_episodes()
        ends = layout.segment_ends(last) > 0
        flags = ends * 1
        segment = mask_backend.cumsum(flags) - flags
        complete = (last[mask_backend.where(ends)[0]] > 0) * 1
        n_complete = int(mask_backend.sum(complete))
        if n_complete < n_episodes:
            raise IndexError(f"The dataset holds {n_complete} complete episodes, {n_episodes} were requested.")
        kept = ((complete > 0) & (mask_backend.cumsum(complete) <= n_episodes))[segment]

        envs, rows = mask_backend.where(mask.T)
        selected = mask_backend.zeros(*mask.shape, dtype=bool, device=device)
        selected[rows, envs] = kept
        first_kept = mask_backend.min(mask_backend.where(selected, mask_backend.expand_dims(
            mask_backend.arange(0, len(mask), device=device), 1), len(mask)), dim=0)
        first_active = mask_backend.min(mask_backend.where(mask, mask_backend.expand_dims(
            mask_backend.arange(0, len(mask), device=device), 1), len(mask)), dim=0)
        head = mask_backend.where(first_kept == first_active, self._layout.head, int(EpisodeLayout.Boundary.FRESH))

        view = self.create_raw_instance(self._dataset_info)
        view._extras = self._extras
        view._data = self._data
        view._agent_data = self._agent_data
        view._layout = self._layout.with_head(head)
        view._history_state = self._history_state
        view._mask_data = self._allocate_mask(selected)
        view._n_steps = int(mask_backend.sum(kept))

        return view

    def select_random_samples(self, n_samples):
        """
        Return the randomly picked desired number of steps, drawn among the active ones with replacement.

        Args:
            n_samples (int): the number of steps to pick from the dataset.

        Returns:
            A flat :class:`Dataset` holding the picked steps.

        """
        return self.flatten().select_random_samples(n_samples)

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
        Return the active steps as a batch of arrays, row by row, holding the mask of the rows. The returned ``last``
        flags are the :attr:`last_or_boundary` flags of the active steps.

        Args:
            to (str, None):  the backend to be used for the returned arrays. By default, the dataset backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one;
            get_policy_state (bool, False): whether the batch also holds the policy state and policy next state
                arrays.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` holding the state, action, reward, next state, absorbing and
            last arrays of the active steps, the mask and, when requested, the policy states.

        Raises:
            AssertionError: if the policy state is requested from a dataset that does not store it.

        """
        if to is None:
            to = self._dataset_info.env_backend_name
        mask = self.mask
        cells = ArrayBackend.get_array_backend_from(mask).nonzero(mask > 0, size=self.n_steps)
        arrays = [self._gather_cells(array, cells) for array in (self.state, self.action, self.reward,
                                                                 self.next_state, self.absorbing,
                                                                 self.last_or_boundary)]
        arrays = self._convert(*arrays, to=to, device=device)
        mask = self._convert(mask, to=to, backend=ArrayBackend.get_array_backend_from(mask), device=device)[0]
        policy_state, next_policy_state = self.parse_policy_state(to, device) if get_policy_state else (None, None)

        return Batch(*arrays, policy_state=policy_state, next_policy_state=next_policy_state, mask=mask)

    def parse_policy_state(self, to=None, device=None):
        """
        Return the policy state arrays of the active steps, row by row.

        Args:
            to (str, None): the backend to be used for the returned arrays. By default, the policy's backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one.

        Returns:
            A tuple containing the policy state and policy next state arrays.

        Raises:
            AssertionError: if the dataset does not store the policy state.

        """
        assert self.is_stateful, "The policy state is requested, but the dataset does not store it."
        if to is None:
            to = self._dataset_info.agent_backend_name
        mask = self.mask
        cells = self._agent_rows(ArrayBackend.get_array_backend_from(mask).nonzero(mask > 0, size=self.n_steps))
        arrays = [self._gather_cells(array, cells) for array in self._agent_policy_state()]
        return self._convert(*arrays, to=to, backend=self._dataset_info.agent_backend, device=device)

    def history_entries(self, name, cells, steps_before):
        """
        Get the retained entries of a history stream that precede the first stored step of an environment continuing
        an episode.

        Args:
            name (str): the name of the stream;
            cells (Array): cells of the dataset, ``row * n_envs + env``, in the backend of the dataset;
            steps_before (Array): for each cell, how many steps before it the entry is taken, in the backend of the
                dataset.

        Returns:
            The entry of each cell and whether it exists, in the backend of the retained entries; ``None`` when the
            stream has no retained entries.

        """
        windows = self._history_state.windows(name)
        entries = None
        if windows is not None:
            backend = ArrayBackend.get_array_backend_from(cells)
            device = backend.get_device(cells)
            n_envs = self._data.n_envs
            mask = self.mask > 0
            rows = backend.expand_dims(backend.arange(0, len(mask), device=device), 1)
            first_row = backend.min(backend.where(mask, rows, len(mask)), dim=0)
            env = cells % n_envs
            reach = windows.shape[1]
            exists = (cells // n_envs == first_row[env]) & (steps_before >= 1) & (steps_before <= reach) & \
                (self._layout.head[env] == int(EpisodeLayout.Boundary.CONTINUING))
            target = ArrayBackend.get_array_backend_from(windows)
            target_device = target.get_device(windows)
            env, slot = target.convert(env, backend.clip(reach - steps_before, 0, reach - 1), backend=backend,
                                       device=target_device)
            entries = windows[env, slot], target.convert_mask(exists, backend=backend, device=target_device)
        return entries

    def item(self):
        """
        Not supported on a vectorized dataset.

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
                                   self.mask, to=backend, device=device)

        dataset_info = DataBufferInfo(backend, backend, device, device, self._dataset_info.horizon,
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
        result._n_steps = self._n_steps

        return result

    @classmethod
    def generate(cls, mdp_info, agent_info, n_steps=None, n_episodes=None, core_counts_episodes=False):
        """
        Build an empty dataset collecting the steps of the parallel environments of the given MDP.

        Args:
            mdp_info (MDPInfo): information about the MDP;
            agent_info (AgentInfo): information about the agent;
            n_steps (int, None): the number of steps to preallocate;
            n_episodes (int, None): the number of episodes to preallocate;
            core_counts_episodes (bool, False): whether the collection is counted in episodes.

        Returns:
            The empty dataset.

        """
        dataset_info = cls._create_info(mdp_info, agent_info)

        return cls(dataset_info, n_steps, n_episodes, core_counts_episodes)

    @classmethod
    def create_raw_instance(cls, dataset_info=None):
        new_dataset = super().create_raw_instance(dataset_info)

        new_dataset._mask_data = None
        new_dataset._mask_shared = False
        new_dataset._n_steps = None
        new_dataset._data_shared = False
        new_dataset._last_row_steps = None
        new_dataset._stream = False

        return new_dataset

    @property
    def capacity(self):
        capacity = super().capacity
        if capacity is None:
            return None
        return min(capacity, self._mask_data.capacity)

    @property
    def is_vectorized(self):
        return True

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
    def last_or_boundary(self):
        """
        The flags marking the final step of every stored segment, by row and environment: every ``last``, every step
        whose environment is not active in the next row or does not follow it there, and the steps of the final row.

        """
        ends = self._layout.segment_ends(self._last_array(), self.mask)
        return list(ends) if self._dataset_info.env_backend_name == 'list' else ends

    @property
    def n_episodes(self):
        return ((self._last_array() > 0) & (self.mask > 0)).sum()

    @property
    def n_absorbing_episodes(self):
        return ((self._absorbing_array() > 0) & (self.mask > 0)).sum()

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
        return GridLayout(dataset_info.env_backend_name, n_envs, boundary_shape, dataset_info.env_device)

    def _flat_boundary(self, mask):
        """
        Returns:
            The boundary codes of the active steps in :meth:`flatten` order, the environment of each of them and
            whether each one follows a step of the same environment.

        """
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        device = self._dataset_info.env_device
        counts = mask_backend.sum(mask, dim=0)
        env_of_row = mask_backend.repeat(mask_backend.arange(0, len(counts), device=device), counts)
        if self._layout.stores_boundary_codes:
            boundary = mask_backend.pack_padded_sequence(self._layout.array(), mask)
        else:
            dtype = self._dataset_info.env_backend.to_backend_dtype('int8')
            boundary = mask_backend.zeros(len(env_of_row), dtype=dtype, device=device)
        same_env = env_of_row[1:] == env_of_row[:-1]
        first_env_step = mask_backend.ones(min(len(boundary), 1), dtype=bool, device=device)
        env_start = mask_backend.concatenate([first_env_step, ~same_env])
        boundary = mask_backend.where(env_start, self._layout.head[env_of_row], boundary)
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
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        last = mask_backend.pack_padded_sequence(self._last_array(), mask)
        return (layout, last, *(env_backend.pack_padded_sequence(array, mask) for array in arrays))

    def _gather_cells(self, array, cells):
        if isinstance(array, list):
            n_envs = self._data.n_envs
            return [array[int(cell) // n_envs][int(cell) % n_envs] for cell in cells]
        else:
            return array.reshape((-1,) + tuple(array.shape[2:]))[cells]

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

    def _absorbing_array(self):
        if len(self) == 0:
            return self._dataset_info.env_backend.zeros(0, self._data.n_envs, dtype=bool,
                                                        device=self._dataset_info.env_device)
        return super()._absorbing_array()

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

    def _own_data(self):
        if self._data_shared:
            self._extras = self._extras.copy()
            self._data = self._data.get_view(slice(None), copy=True)
            if self._agent_data is not None:
                self._agent_data = self._agent_data.get_view(slice(None), copy=True)
            self._data_shared = False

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

        mask_backend = ArrayBackend.get_array_backend_from(mask)
        boundary, env_of_row, same_env = self._flat_boundary(mask)
        env_start = mask_backend.concatenate([mask_backend.ones(min(len(boundary), 1), dtype=bool, device=device),
                                              ~same_env])
        env_end = mask_backend.concatenate([~same_env, mask_backend.ones(1, dtype=bool, device=device)])
        open_end = env_end & ~(mask_backend.as_array(lasts, device=device) > 0)
        open_heads = mask_backend.where(env_start & (boundary & int(EpisodeLayout.Boundary.CONTINUING) > 0))[0]
        open_tails = mask_backend.where(open_end)[0]

        policy_state = None
        policy_next_state = None

        if self.is_stateful:
            policy_mask = agent_backend.convert_mask(mask, backend=env_backend, device=self._dataset_info.agent_device)
            policy_state, policy_next_state = self._agent_policy_state()
            policy_state = agent_backend.pack_padded_sequence(policy_state, policy_mask)
            policy_next_state = agent_backend.pack_padded_sequence(policy_next_state, policy_mask)

        flat_extras = self._extras.flatten(mask, self.n_steps)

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
        positions, is_episode_start = flat._layout.segment_starts(flat._last_array())
        flat._history_state = self._history_state.emit(positions, env_of_row[positions], is_episode_start, mask_backend)

        return flat

    def _add_all_save_attr(self):
        super()._add_all_save_attr()
        self._add_save_attr(
            _mask_data='mushroom',
            _mask_shared='primitive',
            _n_steps='primitive',
            _data_shared='primitive',
            _last_row_steps='primitive',
            _stream='primitive'
        )

    @staticmethod
    def _first_rows(container, n_rows):
        rows = container.get_view(slice(0, n_rows))
        if container.capacity is not None:
            rows.reserve(container.capacity)
        return rows

    @staticmethod
    def _split_row(mask, n_steps):
        backend = ArrayBackend.get_array_backend_from(mask)
        row_ends = backend.cumsum(backend.sum(mask, dim=1), dim=0)
        split_row = backend.sum(row_ends < n_steps)
        split_row, split_end = backend.to_numpy(backend.stack([split_row, row_ends[split_row]], dim=0)).tolist()
        return split_row + 1, split_end > n_steps

    @staticmethod
    def _compute_base_shape(dataset_info, n_steps, n_episodes, core_counts_episodes):
        n_envs = dataset_info.n_envs
        if dataset_info.env_backend_name == 'list' or n_envs == 1:
            return Dataset._compute_base_shape(dataset_info, n_steps, n_episodes, core_counts_episodes)

        horizon = dataset_info.horizon
        if n_steps is not None:
            n_samples = n_steps
        else:
            assert math.isfinite(horizon)
            n_samples = horizon * n_episodes

        if n_episodes:
            return math.ceil(n_episodes / n_envs) * horizon, min(n_episodes, n_envs)
        elif core_counts_episodes:
            return math.ceil(n_samples / n_envs) + 1 + horizon, n_envs
        else:
            return math.ceil(n_samples / n_envs) + 1, n_envs
