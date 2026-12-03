from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.circular_dataset import CircularDataset

from ..layout import StreamRingLayout


class SequentialCircularDataset(CircularDataset):
    """
    Implementation of :class:`CircularDataset` for a single environment, whose rows are indexed by buffer position.

    """
    def append_replay_batch(self, dataset):
        """
        Write a dataset at the write head, moving it forward. The dataset is converted to the backend and device of
        the buffer, and the episodes of joined datasets are reordered as by :meth:`Dataset.contiguous`. Its step
        information, episode information and policy parameters are dropped. A dataset starting with a continuing row
        continues the episode left open by the previous write when it is written right after it; otherwise that episode
        is closed. A row that does not follow the previous row of the dataset ends the episode of that row. An empty
        dataset writes nothing and leaves the open episode open.

        Args:
            dataset (Dataset): the dataset to write.

        Returns:
            The buffer position of every row of ``dataset``, in its order, ``None`` as every row is written, and the
            write head before the write.

        Raises:
            AssertionError: if ``dataset`` is a circular dataset, or continues or leaves open more than one episode;
            ValueError: if the dataset holds more rows than the buffer, or continues an episode and none is left open.

        """
        assert not dataset.is_circular, "Cannot append a circular dataset."
        if len(dataset) > self._layout.max_size:
            raise ValueError(f"Cannot write {len(dataset)} rows to a buffer of {self._layout.max_size} rows.")
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device
        start = self._layout.write_head
        if len(dataset) == 0:
            return backend.zeros(0, dtype=int, device=device), None, start

        dataset, order = dataset._glued()
        dataset = dataset.to_backend(self._dataset_info.env_backend_name, device=device)
        n = len(dataset)

        heads, tails = dataset._layout.pending_heads(), dataset._layout.pending_tails(dataset.last)
        assert len(heads) <= 1 and len(tails) <= 1, \
            "A circular dataset of a single environment holds at most one open episode."

        positions = self._prepare_write(n, heads)
        self._write_rows(dataset)
        breaks = dataset._layout.breaks()
        if breaks is not None and n > 1:
            self.last[positions[:-1]] = self.last[positions[:-1]] | breaks[1:]
            tails = tails[~self.last[positions[tails]]]
        self._layout.set_tails(tails, positions)

        if order is not None:
            order = ArrayBackend.convert(order, to=self._dataset_info.env_backend_name, device=device)
            written = positions
            positions = backend.zeros(n, dtype=int, device=device)
            positions[order] = written

        return positions, None, start

    def append(self, step, info):
        """
        Write one step at the write head, moving it forward. The step continues the episode left open by the previous
        write, if any.

        Args:
            step (tuple): the transition, one entry per environment field followed by the policy state fields when
                the dataset is stateful;
            info (dict): the step information, dropped.

        """
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device
        no_rows = backend.zeros(0, dtype=int, device=device)
        first_row = backend.arange(0, 1, device=device)
        heads = first_row if len(self._layout.ring_tails) > 0 else no_rows
        start = self._layout.write_head
        positions = self._prepare_write(1, heads)

        if self._layout.full:
            self._data[start] = step[:len(self._Field)]
            if self._agent_data is not None:
                self._agent_data[start] = step[len(self._Field):]
        else:
            self._store_step(step)
        self._layout.advance(1)

        tails = no_rows if bool(step[self._Field.LAST]) else first_row
        self._layout.set_tails(tails, positions)

    def clear(self, history_context=None):
        """
        Drop every stored row, moving the write head back to the start of the buffer.

        Args:
            history_context (HistoryContext, None): unused; the rows written next continue no episode.

        """
        self._layout.clear()
        self._clear_rows()

    def to_backend(self, backend, device=None):
        """
        Return a copy of this dataset converted to the given backend.

        Args:
            backend (str): target backend (``'numpy'``, ``'torch'``, or ``'list'``);
            device (str, None): device the converted dataset is placed on, or ``None`` for the default one.

        Returns:
            A new circular dataset with the capacity, the rows at their buffer positions and the write head of this
            one, in the requested backend, or ``self`` if the backend and the device already match.

        Raises:
            NotImplementedError: if converting to ``'list'`` a dataset holding policy states.

        """
        converted = super().to_backend(backend, device)
        if converted is self:
            return self

        dataset = self._create_instance(converted._dataset_info)
        dataset._append_rows(converted)
        dataset._layout = converted._layout

        return dataset

    def sample(self, n_samples, device=None, n_hops=0):
        """
        Draw stored steps uniformly. Once the buffer has wrapped, the ``n_hops`` oldest positions are not drawn.

        Args:
            n_samples (int): the number of steps to draw;
            device (str, None): the device of the drawn positions;
            n_hops (int, 0): the number of previous buffer positions each drawn step needs.

        Returns:
            The drawn buffer positions.

        """
        if self._layout.full and n_hops > 0:
            draws = self.backend.randint(0, self.size - n_hops, (n_samples,), device=device)
            stop = self._layout.write_head + n_hops
            if stop > self._layout.max_size:
                return draws + (stop - self._layout.max_size)
            return draws + (draws >= self._layout.write_head) * n_hops
        return self.backend.randint(0, self.size, (n_samples,), device=device)

    def stored(self, positions):
        """
        Args:
            positions (Array): buffer positions.

        Returns:
            Whether each position holds a step, which every stored position does.

        """
        backend = ArrayBackend.get_array_backend_from(positions)
        return backend.ones(len(positions), dtype=bool, device=backend.get_device(positions))

    def _prepare_write(self, n, heads):
        max_size = self._layout.max_size
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device
        positions = (backend.arange(0, n, device=device) + self._layout.write_head) % max_size

        to_close, (paired_tails, paired_heads) = self._layout.pair(heads)
        if len(to_close) > 0:
            self.last[to_close] = True
        if len(paired_tails) > 0:
            adjacent = (positions[paired_heads] - paired_tails) % max_size == 1
            self.last[paired_tails] = self.last[paired_tails] | ~adjacent

        return positions

    def _write_rows(self, dataset):
        n_total = len(dataset)
        n = n_total
        max_size = self._layout.max_size
        head = self._layout.write_head

        if not self._layout.full:
            remaining = max_size - len(self)
            if n <= remaining:
                self._append_rows(dataset)
                self._layout.advance(n_total)
                return

            self._append_rows(dataset[:remaining])
            head = 0
            dataset = dataset[remaining:]
            n -= remaining

        first = min(n, max_size - head)
        self._overwrite_rows(head, dataset, slice(0, first))
        if n > first:
            self._overwrite_rows(0, dataset, slice(first, n))
        self._layout.advance(n_total)

    def _append_rows(self, other):
        self._data.append_batch(other._data)
        if self._agent_data is not None:
            self._agent_data.append_batch(other._agent_data)

    def _overwrite_rows(self, start, dataset, rows):
        stop = start + rows.stop - rows.start
        self._data[start:stop] = dataset._data[rows]
        if self._agent_data is not None:
            self._agent_data[start:stop] = dataset._agent_data[rows]

    def _create_instance(self, dataset_info):
        """
        Args:
            dataset_info (DatasetInfo): the information of the new dataset.

        Returns:
            A new, empty dataset of the same class, with the capacity of this one.

        """
        return SequentialCircularDataset(dataset_info, self._layout.max_size)

    def _create_layout(self, dataset_info, n_steps, n_envs):
        return StreamRingLayout(dataset_info.env_backend_name, n_steps, dataset_info.env_device)
