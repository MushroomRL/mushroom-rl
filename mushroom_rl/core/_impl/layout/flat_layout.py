from .episode_layout import EpisodeLayout


class FlatLayout(EpisodeLayout):
    """
    Base class for the row structure of a flat dataset: how its rows form episodes, including the episodes it
    continues from the dataset before it and the ones it leaves open to the dataset after it.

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

        serialization = self._backend.get_backend_serialization()
        self._add_save_attr(
            _shape='primitive',
            _first='primitive',
            _open_heads=serialization,
            _open_tails=serialization
        )

    def append_batch(self, other, last):
        """
        Append the rows of another layout to this non-empty one, pairing its continuing episodes with the open ones of
        this layout.

        Args:
            other (FlatLayout): the non-empty layout to append;
            last: the ``last`` flags of this layout.

        Returns:
            The layout holding the rows of both, which is this one unless its kind has to change, and whether the
            first appended row continues the final row.

        Raises:
            ValueError: if the two layouts cannot be joined;
            AssertionError: if ``other`` cannot be appended in place.

        """
        stitched, tails, heads = self._pair(other, last)
        assert heads is None, \
            "Cannot append in place a dataset whose continuing episodes do not continue the final row."
        open_heads, open_tails = self._joined_ends(other)
        layout = self._append(other, stitched)
        layout._open_heads, layout._open_tails = open_heads, open_tails
        return layout, stitched

    def concatenate(self, other, last, other_last):
        """
        Join this layout and another one, pairing in order the continuing episodes of ``other`` with the open ones of
        this layout. The rows of every continuing episode of ``other`` are moved right after the episode they continue;
        the other rows keep their order.

        Args:
            other (FlatLayout): the layout that follows;
            last: the ``last`` flags of this layout;
            other_last: the ``last`` flags of ``other``.

        Returns:
            The joined layout; whether the first row of ``other`` continues the final row; for every row of the joined
            layout the row it comes from, counting the rows of ``other`` after the ones of this layout, or ``None`` when
            no row is moved; and the rows, in the same count, that continue an episode of this layout, or ``None`` when
            no row is moved.

        Raises:
            ValueError: if the two layouts cannot be joined.

        """
        stitched, tails, heads = self._pair(other, last)
        result = self._joined(other, stitched)
        if heads is None:
            result._open_heads, result._open_tails = self._joined_ends(other)
            return result, stitched, None, None

        n = len(self)
        heads = heads + n
        result, order = result._interleaved(tails, heads)
        inverse = self._backend.zeros(len(order), dtype=int, device=self._device)
        inverse[order] = self._backend.arange(0, len(order), device=self._device)
        result._open_heads = inverse[self.pending_heads()]
        result._open_tails = inverse[other.pending_tails(other_last) + n]
        return result, stitched, order, heads

    def reorders(self, other, last):
        """
        Check whether joining another layout reorders the rows.

        Args:
            other (FlatLayout): the layout that follows;
            last: the ``last`` flags of this layout.

        Returns:
            Whether a continuing episode of ``other`` does not continue the final row of this layout.

        Raises:
            ValueError: if the two layouts cannot be joined.

        """
        _, _, heads = self._pair(other, last)
        return heads is not None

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

    def first_episodes(self, last, n_episodes):
        """
        Find the rows of the first complete episodes, the ones that start and end in this layout.

        Args:
            last: the ``last`` flags of this layout;
            n_episodes (int): the number of episodes.

        Returns:
            Whether each row belongs to one of the first ``n_episodes`` complete episodes.

        Raises:
            IndexError: if the layout holds fewer than ``n_episodes`` complete episodes.

        """
        ends = self.segment_ends(last) > 0
        flags = ends * 1
        segment = self._backend.cumsum(flags) - flags
        _, starts_episode = self.segment_starts(last)
        complete = ((last[self._backend.where(ends)[0]] > 0) & starts_episode) * 1
        n_complete = int(self._backend.sum(complete))
        if n_complete < n_episodes:
            raise IndexError(f"The dataset holds {n_complete} complete episodes, {n_episodes} were requested.")
        return ((complete > 0) & (self._backend.cumsum(complete) <= n_episodes))[segment]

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
        layout._first = self._first
        layout._open_heads, layout._open_tails = self._open_heads, self._open_tails
        return layout

    def _convert_state(self, layout, backend, device):
        layout = self._copy_state(layout)
        layout._open_heads = self._convert_rows(self._open_heads, backend, device)
        layout._open_tails = self._convert_rows(self._open_tails, backend, device)
        return layout

    def _pair(self, other, last):
        if len(self) == 0 or len(other) == 0:
            return False, None, None
        heads, tails = other.pending_heads(), self.pending_tails(last)
        if len(heads) > 0 and len(heads) != len(tails):
            raise ValueError(f"Cannot append a dataset continuing {len(heads)} episodes to a dataset ending with "
                             f"{len(tails)} open episodes.")
        stitched = len(heads) == 1 and bool(heads[0] == 0) and bool(tails[0] == len(self) - 1)
        if stitched or len(heads) == 0:
            return stitched, None, None
        return False, tails, heads

    def _joined_ends(self, other):
        return self._open_heads, None if other._open_tails is None else other._open_tails + len(self)
