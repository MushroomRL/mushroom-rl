from mushroom_rl.core.array_backend import ArrayBackend

from .episode_layout import EpisodeLayout
from .ring_layout import RingLayout


class StreamRingLayout(RingLayout):
    """
    Class for the row structure of a circular buffer of a single environment, whose stored episodes occupy
    consecutive positions: the write head, whether the buffer has wrapped, and the open episode of the last write.

    """
    def __init__(self, backend, max_size, device=None):
        """
        Constructor.

        Args:
            backend (str): the array backend;
            max_size (int): the capacity of the buffer;
            device (str, None): the device.

        """
        super().__init__(backend, max_size, 1, device)

        self._ring_tails = self._backend.zeros(0, dtype=int, device=self._device)

        self._add_save_attr(_ring_tails=self._backend.get_backend_serialization())

    def pair(self, heads):
        """
        Pair the continuing episode of a dataset about to be written with the open episode of the last write.

        Args:
            heads (Array): the row of the dataset continuing the open episode, if any.

        Returns:
            The buffer position of the open episode to close, if any, and the ``(tails, heads)`` pair of arrays of the
            continued one: the buffer position of the continued open episode and the row continuing it.

        Raises:
            ValueError: if the dataset continues an episode and none is left open.

        """
        no_rows = self._backend.zeros(0, dtype=int, device=self._device)
        to_close = no_rows
        pairs = no_rows, no_rows
        if self.size > 0:
            if len(heads) == 0:
                to_close = self._ring_tails
            elif len(heads) == len(self._ring_tails):
                pairs = self._ring_tails, heads
            else:
                raise ValueError(f"Cannot write a dataset continuing {len(heads)} episodes to a buffer with "
                                 f"{len(self._ring_tails)} open episodes.")
        return to_close, pairs

    def set_tails(self, tails, positions):
        """
        Record the open episode of the rows just written.

        Args:
            tails (Array): the row of the written dataset whose episode is open, if any;
            positions (Array): the buffer position of every written row.

        """
        self._ring_tails = positions[tails]

    def walk_back(self, last, anchors, n_hops):
        """
        Walk back from each anchor along its episode, stopping at the oldest stored step.

        Args:
            last: the ``last`` flags of the buffer;
            anchors (Array): the starting buffer position of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        if not self._full:
            return EpisodeLayout.walk_stream_back(last, anchors, n_hops)

        backend = ArrayBackend.get_array_backend_from(anchors)
        raw = (anchors[:, None] - backend.arange(0, n_hops + 1, device=backend.get_device(anchors))[None, :]) \
            % self._n_rows
        exists = (raw[:, :-1] != self._write_head) & ~(last[raw[:, 1:]] > 0)
        return EpisodeLayout._straight_walk(anchors, exists, -1, self._n_rows)

    def walk_forward(self, last, anchors, n_hops):
        """
        Walk forward from each anchor along its episode, stopping at the newest stored step.

        Args:
            last: the ``last`` flags of the buffer;
            anchors (Array): the starting buffer position of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        if not self._full:
            return EpisodeLayout.walk_stream_forward(last, anchors, n_hops)

        backend = ArrayBackend.get_array_backend_from(anchors)
        raw = (anchors[:, None] + backend.arange(0, n_hops, device=backend.get_device(anchors))[None, :]) \
            % self._n_rows
        exists = (raw != (self._write_head - 1) % self._n_rows) & ~(last[raw] > 0)
        return EpisodeLayout._straight_walk(anchors, exists, 1, self._n_rows)

    def clear(self):
        """
        Drop every stored row, moving the write head back to the start of the buffer.

        """
        super().clear()
        self._ring_tails = self._backend.zeros(0, dtype=int, device=self._device)

    def to_backend(self, backend, device=None):
        """
        Convert the layout to another backend.

        Args:
            backend (str): the target array backend;
            device (str, None): the target device.

        Returns:
            A new layout with the capacity, the write head and the open episode of this one in the given backend.

        """
        layout = StreamRingLayout(backend, self._n_rows, device)
        layout._write_head, layout._full = self._write_head, self._full
        layout._ring_tails = self._convert_rows(self._ring_tails, backend, device)
        return layout

    @property
    def ring_tails(self):
        """
        Returns:
            The buffer positions of the open episodes of the last write.

        """
        return self._ring_tails
