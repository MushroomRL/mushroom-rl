from mushroom_rl.core.array_backend import ArrayBackend

from ..containers import Container
from .episode_layout import EpisodeLayout


class GridLayout(EpisodeLayout):
    """
    Class for the episode structure of a dataset of parallel environments: every row holds one step of each
    environment, and the steps of each environment form its episodes, possibly with holes.

    """
    def __init__(self, backend, n_envs, shape=(), device=None):
        """
        Constructor. Builds an empty layout.

        Args:
            backend (str): the array backend;
            n_envs (int): the number of parallel environments of each row;
            shape (tuple, ()): the shape of the boundary codes, when stored, capacity included;
            device (str, None): the device.

        """
        super().__init__(backend, device)

        self._n_envs = n_envs
        self._shape = shape
        self._n_rows = 0
        self._head = self._fresh_head()
        self._boundary = None
        self._carried = False
        self._continues_row = False
        self._open_row = False
        self._holes = False

        self._add_save_attr(
            _n_envs='primitive',
            _shape='primitive',
            _n_rows='primitive',
            _head=self._backend.get_backend_serialization(),
            _boundary='mushroom',
            _carried='primitive',
            _continues_row='primitive',
            _open_row='primitive',
            _holes='primitive'
        )

    def __len__(self):
        return self._n_rows

    def append(self, complete=True):
        """
        Append one row, whose steps follow the previous ones.

        Args:
            complete (bool, True): whether every environment is active in the row.

        """
        if self._boundary is not None:
            self._boundary.append(self._none_row())
        self._n_rows += 1
        self._holes = self._holes or not complete

    def append_rows(self, other, mask):
        """
        Append the rows of another layout to this non-empty one: the steps of each environment in ``other`` continue
        its steps in this layout.

        Args:
            other (GridLayout): the non-empty layout to append;
            mask: the mask of the rows of this layout.

        Returns:
            This layout.

        """
        self._head = self._joined_head(other, mask)
        if self._boundary is not None or other._boundary is not None:
            self._boundary = self._rows()
            self._boundary.append_batch(other._rows())
        self._n_rows += len(other)
        self._holes = self._holes or other._holes or self._open_row or other._continues_row
        self._open_row = other._open_row
        return self

    def join_rows(self, other, mask):
        """
        Join the rows of this layout and of another one, as :meth:`append_rows` does.

        Args:
            other (GridLayout): the layout that follows;
            mask: the mask of the rows of this layout.

        Returns:
            A layout with the rows of this layout followed by the rows of ``other``.

        """
        result = GridLayout(self.backend_name, self._n_envs, self._resized(len(self) + len(other)), self._device)
        if self._boundary is not None or other._boundary is not None:
            result._boundary = self._rows() + other._rows()
        result._n_rows = len(self) + len(other)
        result._head = self._joined_head(other, mask)
        result._continues_row, result._open_row = self._continues_row, other._open_row
        result._holes = self._holes or other._holes or self._open_row or other._continues_row
        return result

    def split(self, open_row, n_rows=None):
        """
        Build the layout of steps split off the front of these rows, with a copy of the episode state of the first step
        of each environment. Its first row continues the last row split off before when these rows start with steps
        carried over from it.

        Args:
            open_row (bool): whether the last row of the split-off steps is completed by the next split;
            n_rows (int, None): the number of rows of the split-off steps, which get a copy of their boundary codes;
                by default all the rows, sharing their boundary codes.

        Returns:
            The layout of the split-off steps.

        """
        layout = self.with_head(ArrayBackend.get_array_backend_from(self._head).copy(self._head))
        if n_rows is not None:
            layout._n_rows = n_rows
            if self._boundary is not None:
                layout._boundary = self._boundary.get_view(slice(0, n_rows), copy=True)
        layout._continues_row, layout._open_row = self._carried, open_row
        self._carried = False
        return layout

    def fresh_view(self):
        """
        Returns:
            A layout of the same rows, sharing their boundary codes, whose first steps start episodes.

        """
        return self.with_head(self._fresh_head())

    def mark_holes(self):
        """
        Record that some rows have fewer active environments than the layout.

        """
        self._holes = True

    def with_head(self, head):
        """
        Args:
            head: the boundary code of the first step of each environment.

        Returns:
            A layout of the same rows, sharing their boundary codes, whose first steps have the given codes.

        """
        layout = GridLayout(self.backend_name, self._n_envs, self._shape, self._device)
        layout._n_rows = self._n_rows
        layout._head = head
        layout._boundary = self._boundary
        layout._holes = self._holes
        return layout

    def walk_back(self, last, mask, anchors, n_hops):
        """
        Walk back from each anchor along the column of its environment, stopping at an episode start, at an inactive
        step and at the first row.

        Args:
            last: the ``last`` flags of the steps, by cell;
            mask: the mask of the steps, by cell;
            anchors (Array): the starting cell of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the cell
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            cell reached.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        steps = backend.arange(0, n_hops + 1, device=backend.get_device(anchors))[None, :] * self._n_envs
        raw = anchors[:, None] - steps
        previous = backend.clip(raw[:, 1:], 0, len(last) - 1)
        exists = (raw[:, 1:] >= 0) & ~(last[previous] > 0) & (mask[previous] > 0) & self._follows(raw[:, :-1], backend)
        return EpisodeLayout._straight_walk(anchors, exists, -self._n_envs, None)

    def walk_forward(self, last, mask, anchors, n_hops):
        """
        Walk forward from each anchor along the column of its environment, stopping at an episode end, at an inactive
        step and at the last row.

        Args:
            last: the ``last`` flags of the steps, by cell;
            mask: the mask of the steps, by cell;
            anchors (Array): the starting cell of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays, as in :meth:`walk_back`.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        raw = anchors[:, None] + backend.arange(0, n_hops, device=backend.get_device(anchors))[None, :] * self._n_envs
        nxt = backend.clip(raw + self._n_envs, 0, len(last) - 1)
        exists = (raw + self._n_envs < len(last)) & ~(last[backend.clip(raw, 0, len(last) - 1)] > 0) & \
            (mask[nxt] > 0) & self._follows(nxt, backend)
        return EpisodeLayout._straight_walk(anchors, exists, self._n_envs, None)

    def segment_ends(self, last, mask):
        """
        Find the final step of every stored segment of each environment.

        Args:
            last: the ``last`` flags of the rows;
            mask: the mask of the rows.

        Returns:
            The flags of the final step of every stored segment, by row and environment: every ``last``, every step
            whose environment is not active in the next row or does not follow it there, and the steps of the final
            row.

        """
        backend = ArrayBackend.get_array_backend_from(last)
        ends = last > 0
        if len(ends) > 0:
            follows = mask[1:] > 0
            if self._boundary is not None:
                follows = follows & (self.array()[1:] == int(EpisodeLayout.Boundary.NONE))
            final = backend.ones(1, self._n_envs, dtype=bool, device=backend.get_device(last))
            ends = backend.concatenate([ends[:-1] | ~follows, final])
        return ends

    def advance_head(self, consumed_mask, last):
        """
        Move the first step of each environment past the steps of ``consumed_mask``: an environment with consumed
        steps now starts with the step after its last consumed one, continuing its episode unless that step ended it.

        Args:
            consumed_mask: the mask of the steps removed from the front of each environment;
            last: the ``last`` flags of the rows.

        """
        n_rows = len(consumed_mask)
        if n_rows > 0:
            mask_backend = ArrayBackend.get_array_backend_from(consumed_mask)
            steps = mask_backend.expand_dims(mask_backend.arange(0, n_rows, device=self._device), 1)
            last_step = mask_backend.max(mask_backend.where(consumed_mask, steps, -1), dim=0)
            last_row = mask_backend.clip(last_step, 0, n_rows - 1)
            envs = mask_backend.arange(0, self._n_envs, device=self._device)
            continues = ~(last[last_row, envs] > 0)
            head = mask_backend.where(continues, int(EpisodeLayout.Boundary.CONTINUING), self._fresh_head())
            self._head = mask_backend.where(mask_backend.sum(consumed_mask, dim=0) > 0, head, self._head)

    def reserve(self, capacity):
        """
        Ensure the layout can hold at least ``capacity`` rows.

        Args:
            capacity (int): the number of rows.

        """
        if len(self._shape) > 0 and capacity > self._shape[0]:
            self._shape = (capacity,) + self._shape[1:]
        if self._boundary is not None:
            self._boundary.reserve(capacity)

    def compact(self, start):
        """
        Keep the rows from ``start`` on, moved to the front.

        Args:
            start (int): the first row kept.

        """
        self._n_rows -= start
        if self._boundary is not None:
            self._boundary.compact(start)
        self._carried = self._n_rows > 0

    def clear(self):
        """
        Drop every row, keeping the episode state of the first step of each environment.

        """
        self._n_rows = 0
        if self._boundary is not None:
            self._boundary.clear()
        self._carried = self._continues_row = self._open_row = self._holes = False

    def view(self, index, last, mask):
        """
        Select rows as the layout of a standalone dataset, where the first selected step of each environment starts
        an episode. A step whose previous step in its environment is not the previous selected step of that
        environment is preceded by a gap: there, a step that starts or continues an episode on its own keeps doing
        so; any other step continues its episode, or starts one if the step before it ended an episode.

        Args:
            index (slice or Array): the rows selected;
            last: the ``last`` flags of the rows;
            mask: the mask of the rows.

        Returns:
            The layout of the selected rows.

        """
        if isinstance(index, slice) and index.step in (None, 1):
            start, stop, _ = index.indices(self._n_rows)
            layout = GridLayout(self.backend_name, self._n_envs, self._shape, self._device)
            layout._n_rows = max(stop - start, 0)
            layout._holes = self._holes or self._continues_row or self._open_row
            if self._boundary is not None:
                layout._boundary = self._boundary.get_view(index, copy=True)
            return layout

        last_backend = ArrayBackend.get_array_backend_from(last)
        rows = last_backend.arange(0, self._n_rows, device=self._device)[index]
        layout = GridLayout(self.backend_name, self._n_envs, self._shape, self._device)
        layout._n_rows = len(rows)
        layout._holes = self._holes or self._continues_row or self._open_row
        layout._boundary = self._rows().get_view(rows, copy=True)
        if len(rows) > 1:
            mask = last_backend.as_array(mask, device=self._device) > 0
            source_previous, source_exists = self._previous_active(mask, last_backend)
            view_mask = mask[rows]
            view_previous, view_exists = self._previous_active(view_mask, last_backend)
            previous = source_previous[rows]
            has_previous = source_exists[rows]
            envs = last_backend.arange(0, self._n_envs, device=self._device)[None, :]
            gap = view_exists & ~(has_previous & (rows[view_previous] == previous))
            ended = last[previous, envs] > 0
            head = last_backend.as_array(self._head, device=self._device)[None, :]
            starts = last_backend.where(has_previous, last_backend.where(ended, int(EpisodeLayout.Boundary.FRESH),
                                                                         int(EpisodeLayout.Boundary.CONTINUING)), head)
            n = len(rows)
            column = layout._boundary.column()
            grid = last_backend.as_array(column, device=self._device) if isinstance(column, list) else column
            breaks = view_mask[1:n] & gap[1:n] & (grid[1:n] == int(EpisodeLayout.Boundary.NONE))
            grid[1:n] = last_backend.where(breaks, starts[1:n], grid[1:n])
            if isinstance(column, list):
                column[:] = list(grid)
        return layout

    def breaks(self):
        """
        Returns:
            Whether each step does not follow the previous step of its environment, or ``None`` when every step does.

        """
        if self._boundary is None:
            return None
        return self.array() & int(EpisodeLayout.Boundary.BREAK) > 0

    def array(self):
        """
        Returns:
            The stored boundary codes as an array.

        """
        return self._backend.as_array(self._boundary.column(), device=self._device)

    def to_backend(self, backend, device=None):
        """
        Convert the layout to another backend.

        Args:
            backend (str): the target array backend;
            device (str, None): the target device.

        Returns:
            A new layout holding the same rows in the given backend.

        """
        shape = (len(self), self._n_envs) if backend != 'list' else ()
        layout = GridLayout(backend, self._n_envs, shape, device)
        layout._n_rows = self._n_rows
        layout._carried, layout._continues_row = self._carried, self._continues_row
        layout._open_row, layout._holes = self._open_row, self._holes
        layout._head = ArrayBackend.convert(self._head, to='numpy' if backend == 'list' else backend, device=device)
        if self._boundary is not None:
            target = ArrayBackend.get_array_backend(backend)
            column = target.zeros(len(self), self._n_envs, dtype=target.to_backend_dtype('int8'), device=device)
            if len(self) > 0:
                column[:] = ArrayBackend.convert(self._boundary.column(), to=backend, backend=self._backend,
                                                 device=device)
            layout._boundary = Container.from_array([column], device=device, backend=backend, n_envs=self._n_envs)
        return layout

    @property
    def size(self):
        """
        Returns:
            The number of cells of the stored rows, one per environment of each row.

        """
        return len(self) * self._n_envs

    @property
    def stores_boundary_codes(self):
        """
        Returns:
            Whether the layout stores the boundary code of each step.

        """
        return self._boundary is not None

    @property
    def continues_row(self):
        """
        Returns:
            Whether the first row continues the partial last row of the steps split off before.

        """
        return self._continues_row

    @property
    def open_row(self):
        """
        Returns:
            Whether the last row is partial, completed by the first row of the next split.

        """
        return self._open_row

    @property
    def has_holes(self):
        """
        Returns:
            Whether a row was appended with fewer active environments than the layout.

        """
        return self._holes

    @property
    def head(self):
        """
        Returns:
            The boundary code of the first stored step of each environment: ``FRESH`` when it starts an episode,
            ``CONTINUING`` when it continues one.

        """
        return self._head

    def _follows(self, cells, backend):
        if self._boundary is None:
            return backend.ones(*cells.shape, dtype=bool, device=backend.get_device(cells))
        codes = backend.as_array(self._boundary.column(), device=self._device).reshape(-1)
        return codes[backend.clip(cells, 0, len(codes) - 1)] == int(EpisodeLayout.Boundary.NONE)

    def _fresh_head(self):
        head = self._backend.zeros(self._n_envs, dtype=self._backend.to_backend_dtype('int8'), device=self._device)
        head[:] = int(EpisodeLayout.Boundary.FRESH)
        return head

    def _joined_head(self, other, mask):
        head_backend = ArrayBackend.get_array_backend_from(self._head)
        return head_backend.where(head_backend.sum(mask, dim=0) > 0, self._head, other._head)

    def _rows(self):
        if self._boundary is not None:
            return self._boundary
        dtype = self._backend.to_backend_dtype('int8')
        rows = Container.create(self.backend_name, [self._shape], [dtype], self._device, self._n_envs)
        if self._n_rows > 0:
            codes = self._backend.zeros(self._n_rows, self._n_envs, dtype=dtype, device=self._device)
            rows.append_batch(Container.from_array([codes], device=self._device, backend=self.backend_name,
                                                   n_envs=self._n_envs))
        return rows

    def _none_row(self):
        if self.backend_name == 'list':
            return self._backend.zeros(self._n_envs, dtype=self._backend.to_backend_dtype('int8'))
        return int(EpisodeLayout.Boundary.NONE)

    def _previous_active(self, mask, backend):
        """
        Args:
            mask: the mask of the rows;
            backend (ArrayBackend): the backend of the mask.

        Returns:
            The row of the previous active step of every cell's environment, and whether that step exists.

        """
        n_rows = len(mask)
        positions = backend.arange(0, n_rows, device=self._device)[:, None]
        envs = backend.arange(0, self._n_envs, device=self._device)[None, :]
        keys = envs * (n_rows + 1) + backend.where(mask, positions, n_rows)
        active_rows = backend.argsort(keys.T.reshape(-1)) % n_rows
        n_before = backend.cumsum(mask * 1, dim=0) - mask * 1
        previous = active_rows[envs * n_rows + backend.clip(n_before - 1, 0, n_rows - 1)]
        return previous, n_before > 0

    def _resized(self, n_rows):
        return (n_rows,) + tuple(self._shape[1:]) if self.backend_name != 'list' else ()
