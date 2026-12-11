from mushroom_rl.core.array_backend import ArrayBackend

from .episode_layout import EpisodeLayout


class RingLayout(EpisodeLayout):
    """
    Base class for the row structure of a circular buffer: rows of one step per environment, written at a row write
    head, with the steps indexed by buffer position, ``row * n_envs + env``.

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

        self._add_save_attr(
            _n_rows='primitive',
            _n_envs='primitive',
            _write_head='primitive',
            _full='primitive'
        )

    def __len__(self):
        return self._n_stored

    def advance(self, n_rows):
        """
        Move the write head forward.

        Args:
            n_rows (int): the number of rows written.

        """
        self._full = self._full or self._write_head + n_rows >= self._n_rows
        self._write_head = (self._write_head + n_rows) % self._n_rows

    def history_cut(self, last, anchors, n_hops):
        """
        Check which anchors have a history window reaching a step that is no longer stored.

        Args:
            last: the ``last`` flags of the buffer;
            anchors (Array): the buffer position of each walk;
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

    def clear(self):
        """
        Drop every stored row, moving the write head back to the first row.

        """
        self._write_head = 0
        self._full = False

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
            The number of buffer positions.

        """
        return self._n_rows * self._n_envs

    @property
    def write_head(self):
        """
        Returns:
            The first buffer position of the row the next write starts at.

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
            The number of buffer positions of the stored rows.

        """
        return self._n_stored * self._n_envs

    @property
    def _n_stored(self):
        return self._n_rows if self._full else self._write_head
