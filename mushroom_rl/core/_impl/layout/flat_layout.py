from .episode_layout import EpisodeLayout


class FlatLayout(EpisodeLayout):
    """
    Base class for the row structure of a flat dataset: where each stored row breaks from the previous one, and the
    episodes left open to the datasets joined before and after it.

    """
    def __init__(self, backend, shape=(), device=None):
        """
        Constructor. Builds an empty layout.

        Args:
            backend (str): the array backend;
            shape (tuple, ()): the shape of the boundary column, capacity included;
            device (str, None): the device.

        """
        super().__init__(backend, device)

        self._shape = shape
        self._first = int(self.Boundary.FRESH)
        self._open_heads = None
        self._open_tails = None
        self._n_joins = 0

        serialization = self._backend.get_backend_serialization()
        self._add_save_attr(
            _shape='primitive',
            _first='primitive',
            _open_heads=serialization,
            _open_tails=serialization,
            _n_joins='primitive'
        )

    def append_batch(self, other, last):
        """
        Append the rows of another layout, pairing its continuing episodes with the open ones of this layout.

        Args:
            other (FlatLayout): the layout to append;
            last: the ``last`` flags of this layout.

        Returns:
            The layout holding the rows of both, which is this one unless its kind has to change, and whether the
            first appended row continues the final row.

        Raises:
            ValueError: if ``other`` continues a number of episodes different from the number left open.

        """
        stitched, glued, heads, tails = self._pair(other, last)
        n_joins = self._n_joins + other._n_joins + int(glued)
        layout = self._append(other, stitched, glued, last)
        layout._open_heads, layout._open_tails, layout._n_joins = heads, tails, n_joins
        return layout, stitched

    def concatenate(self, other, last):
        """
        Join this layout and another one, pairing the continuing episodes of ``other`` with the open ones of this
        layout.

        Args:
            other (FlatLayout): the layout that follows;
            last: the ``last`` flags of this layout.

        Returns:
            The joined layout, and whether the first row of ``other`` continues the final row.

        Raises:
            ValueError: if ``other`` continues a number of episodes different from the number left open.

        """
        stitched, glued, heads, tails = self._pair(other, last)
        result = self._joined(other, stitched, glued, last)
        result._open_heads, result._open_tails = heads, tails
        result._n_joins = self._n_joins + other._n_joins + int(glued)
        return result, stitched

    def clear(self, last):
        """
        Drop every row and the open episodes.

        Args:
            last: the ``last`` flags of the dropped rows; the next appended row continues the final dropped row if its
                episode is open.

        """
        if len(self) > 0:
            self._first = int(self.Boundary.FRESH if bool(last[-1]) else self.Boundary.CONTINUING)
        self._clear_rows()
        self._open_heads = None
        self._open_tails = None
        self._n_joins = 0

    def standalone_view(self, index, last):
        """
        Select rows as the layout of a standalone dataset.

        Args:
            index (slice or Array): the rows selected;
            last: the ``last`` flags of this layout.

        Returns:
            The layout of the selected rows, continuing no episode and leaving none open. A slice keeps the episode
            structure of its rows.

        """
        if isinstance(index, slice) and index.step in (None, 1):
            layout = self._standalone_slice(index, last)
        else:
            starts = self.row_starts(last)[index]
            boundary = self._backend.zeros(len(starts), dtype=self.dtype, device=self._device)
            boundary[:] = int(self.Boundary.CONTINUING)
            boundary[starts] = int(self.Boundary.FRESH)
            layout = self._coded_from_array(boundary)
        layout._open_heads = self._backend.zeros(0, dtype=int, device=self._device)
        layout._open_tails = self._backend.zeros(0, dtype=int, device=self._device)

        return layout

    def episodes_view(self, rows, last):
        """
        Select whole episodes as the layout of a standalone dataset.

        Args:
            rows (Array): the selected rows, increasing and covering whole episodes;
            last: the ``last`` flags of this layout.

        Returns:
            The layout of the selected rows, continuing no episode and leaving none open.

        """
        boundary_code = self._backend.zeros(len(rows), dtype=self.dtype, device=self._device)
        boundary_code[:] = int(self.Boundary.CONTINUING)
        boundary_code[self.row_starts(last)[rows]] = int(self.Boundary.FRESH)
        linked = (rows[1:] == rows[:-1] + 1) & self._follow_previous(rows[1:])
        boundary_code[1:][linked] = int(self.Boundary.NONE)
        return self._coded_from_array(boundary_code,
                                      open_heads=self._backend.zeros(0, dtype=int, device=self._device),
                                      open_tails=self._backend.zeros(0, dtype=int, device=self._device))

    def walk_back(self, last, anchors, n_hops):
        """
        Walk back from each anchor along its episode.

        Args:
            last: the flags of the final row of every stored segment;
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        return EpisodeLayout.walk_stream_back(last, anchors, n_hops)

    def walk_forward(self, last, anchors, n_hops):
        """
        Walk forward from each anchor along its episode.

        Args:
            last: the flags of the final row of every stored segment;
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        return EpisodeLayout.walk_stream_forward(last, anchors, n_hops)

    def pending_heads(self):
        """
        Returns:
            The rows continuing the open episodes of the dataset this one is appended to.

        """
        if self._open_heads is not None:
            return self._open_heads
        if len(self) > 0 and self._code(0) & self.Boundary.CONTINUING:
            return self._backend.arange(0, 1, device=self._device)
        return self._backend.zeros(0, dtype=int, device=self._device)

    def pending_tails(self, last):
        """
        Get the rows whose episode the next appended dataset continues.

        Args:
            last: the ``last`` flags of the rows.

        Returns:
            The rows whose episode the next appended dataset continues.

        """
        if self._open_tails is not None:
            return self._open_tails
        if len(self) > 0 and not bool(last[-1]):
            return self._backend.arange(len(self) - 1, len(self), device=self._device)
        return self._backend.zeros(0, dtype=int, device=self._device)

    @property
    def size(self):
        """
        The number of positions of the stored rows, one per row.

        """
        return len(self)

    @property
    def first(self):
        """
        The boundary code of the first row appended to an empty layout.

        """
        return self._first

    @property
    def n_joins(self):
        """
        The number of joins with episodes to pair across them.

        """
        return self._n_joins

    @property
    def open_tails(self):
        """
        The rows whose episode the next appended dataset continues, or ``None`` for the default.

        """
        return self._open_tails

    @property
    def dtype(self):
        """
        The data type of the boundary codes.

        """
        return self._backend.to_backend_dtype('int8')

    def _coded_from_array(self, boundary, open_heads=None, open_tails=None):
        raise NotImplementedError

    def _resized(self, n_rows):
        return (n_rows,) + tuple(self._shape[1:]) if self.backend_name != 'list' else ()

    def _copy_state(self, layout):
        layout._first, layout._n_joins = self._first, self._n_joins
        layout._open_heads, layout._open_tails = self._open_heads, self._open_tails
        return layout

    def _convert_state(self, layout, backend, device):
        layout = self._copy_state(layout)
        layout._open_heads = self._convert_rows(self._open_heads, backend, device)
        layout._open_tails = self._convert_rows(self._open_tails, backend, device)
        return layout

    def _pair(self, other, last):
        n = len(self)
        if len(other) == 0:
            return False, False, self._open_heads, self._open_tails
        if n == 0:
            return False, False, other._open_heads, other._open_tails
        heads, tails = other.pending_heads(), self.pending_tails(last)
        if len(heads) > 0 and len(heads) != len(tails):
            raise ValueError(f"Cannot append a dataset continuing {len(heads)} episodes to a dataset ending with "
                             f"{len(tails)} open episodes.")
        stitched = len(heads) == 1 and bool(heads[0] == 0) and bool(tails[0] == n - 1)
        glued = not stitched and (len(heads) > 0 or len(tails) > 0)
        other_tails = None if other._open_tails is None else other._open_tails + n
        return stitched, glued, self._open_heads, other_tails

    def _mark_join(self, boundary, n, stitched, glued):
        if stitched:
            boundary.column()[n] = int(self.Boundary.NONE)
        if glued:
            boundary.column()[n] = int(boundary.column()[n]) | int(self.Boundary.BLOCK_START)
