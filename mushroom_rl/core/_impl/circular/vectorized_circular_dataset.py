from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.circular_dataset import CircularDataset

from ..containers import Container
from ..layout import GridRingLayout


class VectorizedCircularDataset(CircularDataset):
    """
    Implementation of :class:`CircularDataset` for parallel environments: every row holds one step of each
    environment, new rows overwrite the oldest ones once it is full, and the steps are indexed by cell,
    ``row * n_envs + env``, the previous step of an environment being the cell ``n_envs`` before. No extra info is
    stored.

    """
    def __init__(self, dataset_info, max_size):
        """
        Constructor.

        Args:
            dataset_info (DatasetInfo): the static information used to build the dataset;
            max_size (int): the capacity of the buffer, in steps; it holds ``max_size // n_envs`` rows.

        """
        super().__init__(dataset_info, max_size)
        self._fill()

    def __len__(self):
        return self._layout.size

    def __add__(self, other):
        raise NotImplementedError("A vectorized circular dataset cannot be joined.")

    def __iadd__(self, other):
        raise NotImplementedError("A vectorized circular dataset cannot be joined.")

    def append_replay_batch(self, dataset):
        """
        Write the rows of a vectorized dataset at the write head, moving it forward. The active steps of each row
        are written to the cells of their environments, and the other cells of the written rows hold no step. A
        dataset whose first row continues the partial row written last completes that row. An environment whose
        first step in the dataset starts an episode ends the episode left open by its newest stored step. The
        dataset is converted to the backend and device of the buffer; its step information, episode information and
        policy parameters are dropped.

        Args:
            dataset (VectorizedDataset): the dataset to write.

        Returns:
            The cell of every step of the written rows, row by row, whether each of them was written, and the first
            cell written.

        Raises:
            ValueError: if the dataset holds more rows than the buffer or a different number of environments.

        """
        n_rows = len(dataset)
        if n_rows > self._layout.n_rows:
            raise ValueError(f"Cannot write {n_rows} rows to a buffer of {self._layout.n_rows} rows.")
        if dataset._data.n_envs != self._layout.n_envs:
            raise ValueError(f"Cannot write {dataset._data.n_envs} environments to a buffer of "
                             f"{self._layout.n_envs} environments.")
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device
        if n_rows == 0:
            return backend.zeros(0, dtype=int, device=device), backend.zeros(0, dtype=bool, device=device), \
                self._layout.write_head

        dataset = dataset.to_backend(self._dataset_info.env_backend_name, device=device)
        grid = dataset._layout
        mask = dataset.mask > 0
        merged = grid.continues_row and self._layout.open_row
        start, rows = self._layout.write_rows(n_rows, grid.continues_row)

        self._layout.close_tails(self.last, grid.head, mask)
        self._write(self._data, dataset._data, rows, mask)
        if self._agent_data is not None:
            agent_mask = self._dataset_info.agent_backend.convert_mask(mask, backend=backend,
                                                                       device=self._dataset_info.agent_device)
            self._write(self._agent_data, dataset._agent_data, rows, agent_mask)
        self._layout.record_write(start, rows, mask, merged, grid.open_row, grid.has_holes)

        envs = backend.arange(0, self._layout.n_envs, device=device)
        cells = (backend.expand_dims(rows, 1) * self._layout.n_envs + envs).reshape(-1)
        return cells, mask.reshape(-1), start * self._layout.n_envs

    def append(self, step, info):
        """
        Raises:
            NotImplementedError: always, a vectorized circular dataset is written a vectorized dataset at a time.

        """
        raise NotImplementedError("A vectorized circular dataset is written a vectorized dataset at a time.")

    def clear(self, history_context=None):
        """
        Drop every stored row, moving the write head back to the first row.

        Args:
            history_context (HistoryContext, None): unused; the rows written next continue no episode.

        """
        self._layout.clear()
        self._history_state = self._history_state.clear()

    def get_view(self, index, copy=False):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized circular dataset cannot be viewed.")

    def flatten(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized circular dataset cannot be flattened.")

    def parse(self, to=None, device=None, get_policy_state=False):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized circular dataset cannot be parsed.")

    def to_backend(self, backend, device=None):
        """
        Raises:
            NotImplementedError: unless the backend and the device already match, returning ``self``.

        """
        if self._same_backend(self._dataset_info.env_backend, self._dataset_info.env_device, backend, device):
            return self
        raise NotImplementedError("A vectorized circular dataset cannot be converted to another backend.")

    def walk_back(self, anchors, n_hops, last=None):
        return self._layout.walk_back(self._walk_last() if last is None else last, anchors, n_hops)

    def walk_forward(self, anchors, n_hops, last=None):
        return self._layout.walk_forward(self._walk_last() if last is None else last, anchors, n_hops)

    def sample(self, n_samples, device=None, n_hops=0):
        """
        Draw stored steps uniformly. Once the buffer has wrapped, the steps of the ``n_hops`` oldest rows are not
        drawn.

        Args:
            n_samples (int): the number of steps to draw;
            device (str, None): the device of the drawn cells;
            n_hops (int, 0): the number of previous cells of the same environment each drawn step needs.

        Returns:
            The drawn cells, or ``None`` when some stored cells hold no step and the cells to draw among must be
            selected first.

        """
        if self._layout.has_holes:
            return None
        return self._layout.sample(n_samples, device, n_hops)

    def stored(self, positions):
        """
        Args:
            positions (Array): cells of the buffer.

        Returns:
            Whether each cell holds a step of the current lap.

        """
        return self._layout.valid[positions]

    @property
    def state(self):
        return self._cells(super().state)

    @property
    def action(self):
        return self._cells(super().action)

    @property
    def reward(self):
        return self._cells(super().reward)

    @property
    def next_state(self):
        return self._cells(super().next_state)

    @property
    def absorbing(self):
        return self._cells(super().absorbing)

    @property
    def last(self):
        return self._cells(super().last)

    @property
    def policy_state(self):
        return self._cells(super().policy_state)

    @property
    def policy_next_state(self):
        return self._cells(super().policy_next_state)

    @property
    def n_episodes(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized circular dataset does not count its episodes.")

    @property
    def n_absorbing_episodes(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A vectorized circular dataset does not count its episodes.")

    @property
    def stride(self):
        """
        Returns:
            The distance between the cells of two consecutive steps of an environment.

        """
        return self._layout.n_envs

    def _write(self, container, source, rows, mask):
        for i in range(container.n_columns):
            column, values = container.column(i), source.column(i)
            cells = mask.reshape(mask.shape + (1,) * (len(column.shape) - 2))
            column[rows] = ArrayBackend.get_array_backend_from(column).where(cells, values, column[rows])

    def _fill(self):
        n_rows = self._layout.n_rows
        base_shape = (n_rows, self._layout.n_envs)
        self._data.append_batch(self._zeros(self._env_specs(self._dataset_info, base_shape),
                                            self._dataset_info.env_backend_name, self._dataset_info.env_device))
        if self._agent_data is not None:
            self._agent_data.append_batch(self._zeros(self._policy_specs(self._dataset_info, base_shape),
                                                      self._dataset_info.agent_backend_name,
                                                      self._dataset_info.agent_device))

    def _zeros(self, specs, backend_name, device):
        backend = ArrayBackend.get_array_backend(backend_name)
        arrays = [backend.zeros(*shape, dtype=dtype, device=device) for shape, dtype in zip(*specs)]
        return Container.from_array(arrays, device=device, backend=backend_name, n_envs=self._layout.n_envs)

    def _cells(self, column):
        return column.reshape((-1,) + tuple(column.shape[2:]))

    def _create_layout(self, dataset_info, n_steps, n_envs):
        return GridRingLayout(dataset_info.env_backend_name, n_steps // n_envs, n_envs, dataset_info.env_device)

    @staticmethod
    def _compute_base_shape(dataset_info, n_steps, n_episodes, core_counts_episodes):
        return n_steps // dataset_info.n_envs, dataset_info.n_envs
