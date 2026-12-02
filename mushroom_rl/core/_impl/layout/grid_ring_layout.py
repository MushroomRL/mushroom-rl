import numpy as np

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject

from .episode_layout import EpisodeLayout


class GridRingLayout(MushroomBackendObject):
    """
    Class for the row structure of a circular buffer of parallel environments: rows of one step per environment,
    written at a row write head, with the steps indexed by cell, ``row * n_envs + env``. Every cell records whether it
    holds a step of the current lap.

    """
    def __init__(self, backend, n_rows, n_envs, device=None):
        """
        Constructor.

        Args:
            backend (str): the array backend;
            n_rows (int): the number of rows of the buffer;
            n_envs (int): the number of parallel environments of each row;
            device (str, None): the device.

        """
        super().__init__(backend, device)

        self._n_rows = n_rows
        self._n_envs = n_envs
        self._write_head = 0
        self._full = False
        self._open_row = False
        self._hole_rows = np.zeros(n_rows, dtype=bool)
        self._valid = self._backend.zeros(n_rows, n_envs, dtype=bool, device=self._device)
        self._tail_rows = self._backend.zeros(n_envs, dtype=int, device=self._device) - 1

        serialization = self._backend.get_backend_serialization()
        self._add_save_attr(
            _n_rows='primitive',
            _n_envs='primitive',
            _write_head='primitive',
            _full='primitive',
            _open_row='primitive',
            _hole_rows='numpy',
            _valid=serialization,
            _tail_rows=serialization
        )

    def __len__(self):
        return self.size

    def write_rows(self, n_rows, continues_row):
        """
        Find the rows a grid of ``n_rows`` rows is written to: from the write head, or from the row before it when the
        grid's first row continues the partial row written last.

        Args:
            n_rows (int): the number of rows of the grid;
            continues_row (bool): whether the grid's first row continues the last row of the previous grid.

        Returns:
            The first row written and the buffer row of every grid row.

        """
        start = (self._write_head - 1) % self._n_rows if continues_row and self._open_row else self._write_head
        rows = (start + self._backend.arange(0, n_rows, device=self._device)) % self._n_rows
        return start, rows

    def close_tails(self, last, head, mask):
        """
        End the open episode of every environment whose first step in the grid about to be written starts an
        episode, writing ``last`` on its newest stored step.

        Args:
            last: the ``last`` flags of the buffer cells;
            head: the boundary code of the first step of each environment in the grid;
            mask: the mask of the grid.

        """
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        envs = mask_backend.arange(0, self._n_envs, device=self._device)
        fresh = (head == int(EpisodeLayout.Boundary.FRESH)) & (mask_backend.sum(mask, dim=0) > 0)
        cells = mask_backend.clip(self._tail_rows, 0, self._n_rows - 1) * self._n_envs + envs
        last[cells] = mask_backend.where(fresh & (self._tail_rows >= 0), True, last[cells])

    def record_write(self, start, rows, mask, merged, open_row, holes):
        """
        Record a written grid: the cells it wrote, the newest step of each environment, the write head, and whether
        its last row stays open to the next grid.

        Args:
            start (int): the first row written;
            rows: the buffer row of every grid row;
            mask: the mask of the grid;
            merged (bool): whether the first grid row completed the partial row written last;
            open_row (bool): whether the grid's last row is completed by the next grid;
            holes (bool): whether a row of the grid has fewer active environments than the buffer.

        """
        mask_backend = ArrayBackend.get_array_backend_from(mask)
        n_rows = len(mask)
        first_valid = self._valid[start] | mask[0] if merged else mask[0]
        self._valid[rows] = mask
        self._valid[start] = first_valid

        steps = mask_backend.expand_dims(mask_backend.arange(0, n_rows, device=self._device), 1)
        newest = mask_backend.max(mask_backend.where(mask, steps, -1), dim=0)
        active = newest >= 0
        self._tail_rows = mask_backend.where(active, (start + mask_backend.clip(newest, 0, n_rows - 1)) % self._n_rows,
                                             self._tail_rows)

        host_rows = (start + np.arange(n_rows)) % self._n_rows
        self._hole_rows[host_rows] = holes | (self._hole_rows[host_rows] & merged & (host_rows == start))
        n_new = n_rows - 1 if merged else n_rows
        self._full = self._full or self._write_head + n_new >= self._n_rows
        self._write_head = (self._write_head + n_new) % self._n_rows
        self._open_row = open_row

    def walk_back(self, last, anchors, n_hops):
        """
        Walk back from each anchor along the column of its environment, stopping at an episode start, at a cell
        holding no step, and at the oldest stored row.

        Args:
            last: the ``last`` flags of the buffer cells;
            anchors (Array): the starting cell of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the cell
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            cell reached.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        device = backend.get_device(anchors)
        steps = backend.arange(0, n_hops + 1, device=device)[None, :] * self._n_envs
        raw = anchors[:, None] - steps
        if self._full:
            raw = raw % self.max_size
            crossing = raw[:, :-1] // self._n_envs == self._write_head
        else:
            crossing = raw[:, 1:] < 0
        previous = backend.clip(raw[:, 1:], 0, self.max_size - 1)
        exists = ~crossing & ~(last[previous] > 0) & self._valid.reshape(-1)[previous]
        return EpisodeLayout._straight_walk(anchors, exists, -self._n_envs, self.max_size)

    def walk_forward(self, last, anchors, n_hops):
        """
        Walk forward from each anchor along the column of its environment, stopping at an episode end, at a cell
        holding no step, and at the newest stored row.

        Args:
            last: the ``last`` flags of the buffer cells;
            anchors (Array): the starting cell of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays, as in :meth:`walk_back`.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        device = backend.get_device(anchors)
        raw = anchors[:, None] + backend.arange(0, n_hops, device=device)[None, :] * self._n_envs
        if self._full:
            raw = raw % self.max_size
        newest = (self._write_head - 1) % self._n_rows
        nxt = (raw + self._n_envs) % self.max_size
        crossing = raw // self._n_envs == newest
        exists = ~crossing & ~(last[raw] > 0) & self._valid.reshape(-1)[nxt]
        return EpisodeLayout._straight_walk(anchors, exists, self._n_envs, self.max_size)

    def history_cut(self, last, anchors, n_hops):
        """
        Check which anchors have a history window reaching a step that is no longer stored.

        Args:
            last: the ``last`` flags of the buffer cells;
            anchors (Array): the cell of each walk;
            n_hops (int): the number of steps to walk back.

        Returns:
            Whether walking back ``n_hops`` steps of the episode of each anchor reaches the oldest stored row and would
            continue past it.

        """
        if self._full:
            positions, valid = self.walk_back(last, anchors, n_hops)
            return ~valid[:, -1] & (positions[:, -1] // self._n_envs == self._write_head)
        backend = ArrayBackend.get_array_backend_from(anchors)
        return backend.zeros(len(anchors), dtype=bool, device=backend.get_device(anchors))

    def sample(self, n_samples, device=None, n_hops=0):
        """
        Draw cells uniformly among the complete stored rows: every stored row but the newest when it is still open to
        the next write and, once the buffer has wrapped, the ``n_hops`` oldest ones.

        Args:
            n_samples (int): the number of cells to draw;
            device (str, None): the device of the drawn cells;
            n_hops (int, 0): the number of previous cells of the same environment each drawn cell needs.

        Returns:
            The drawn cells.

        """
        n_stored = self._n_rows if self._full else self._write_head
        n_complete = n_stored - 1 if self._open_row and n_stored > 0 else n_stored
        oldest = self._write_head if self._full else 0
        skipped = n_hops if self._full else 0
        draws = self._backend.randint(0, (n_complete - skipped) * self._n_envs, (n_samples,), device=device)
        return ((oldest + skipped + draws // self._n_envs) % self._n_rows) * self._n_envs + draws % self._n_envs

    def clear(self):
        """
        Drop every stored row, moving the write head back to the first row.

        """
        self._write_head = 0
        self._full = False
        self._open_row = False
        self._hole_rows[:] = False
        self._valid[:] = False
        self._tail_rows[:] = -1

    @property
    def valid(self):
        """
        Returns:
            Whether every cell holds a step of the current lap, flattened by cell.

        """
        return self._valid.reshape(-1)

    @property
    def has_holes(self):
        """
        Returns:
            Whether a stored row was written with fewer active environments than the buffer.

        """
        n_stored = self._n_rows if self._full else self._write_head
        stored = self._hole_rows if self._full else self._hole_rows[:n_stored]
        return bool(stored.any())

    @property
    def open_row(self):
        """
        Returns:
            Whether the newest row is partial, completed by the next write.

        """
        return self._open_row

    @property
    def n_rows(self):
        """
        Returns:
            The number of rows of the buffer.

        """
        return self._n_rows

    @property
    def n_envs(self):
        """
        Returns:
            The number of parallel environments of each row.

        """
        return self._n_envs

    @property
    def max_size(self):
        """
        Returns:
            The number of cells of the buffer.

        """
        return self._n_rows * self._n_envs

    @property
    def write_head(self):
        """
        Returns:
            The first cell of the row the next grid is written at.

        """
        return self._write_head * self._n_envs

    @property
    def full(self):
        """
        Returns:
            Whether the buffer has wrapped around.

        """
        return self._full

    @property
    def size(self):
        """
        Returns:
            The number of cells of the stored rows.

        """
        return (self._n_rows if self._full else self._write_head) * self._n_envs
