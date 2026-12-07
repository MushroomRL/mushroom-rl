from enum import IntFlag

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject


class EpisodeLayout(MushroomBackendObject):
    """
    Base class for the row structure of a dataset: how its stored steps form episodes.

    """
    class Boundary(IntFlag):
        NONE = 0x0  # the row follows the previous row
        FRESH = 0x1  # the row starts an episode with no past
        CONTINUING = 0x2  # the row continues an episode whose past rows are not the previous row
        BLOCK_START = 0x4  # the row starts a block joined after the rows before it, with episodes to pair across
        BREAK = FRESH | CONTINUING  # the row does not follow the previous row

    def __len__(self):
        raise NotImplementedError

    @staticmethod
    def walk_stream_back(last, anchors, n_hops):
        """
        Walk back from each anchor along a stream of rows delimited by their ``last`` flags.

        Args:
            last: the ``last`` flags of the rows;
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        size = len(last)
        raw = anchors[:, None] - backend.arange(0, n_hops + 1, device=backend.get_device(anchors))[None, :]
        exists = (raw[:, 1:] >= 0) & ~(last[backend.clip(raw[:, 1:], 0, size - 1)] > 0)
        return EpisodeLayout._straight_walk(anchors, exists, -1, None)

    @staticmethod
    def walk_stream_forward(last, anchors, n_hops):
        """
        Walk forward from each anchor along a stream of rows delimited by their ``last`` flags.

        Args:
            last: the ``last`` flags of the rows;
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step exists. A missing step holds the last
            row reached.

        """
        backend = ArrayBackend.get_array_backend_from(anchors)
        size = len(last)
        raw = anchors[:, None] + backend.arange(0, n_hops + 1, device=backend.get_device(anchors))[None, :]
        exists = (raw[:, 1:] < size) & ~(last[backend.clip(raw[:, :-1], 0, size - 1)] > 0)
        return EpisodeLayout._straight_walk(anchors, exists, 1, None)

    @property
    def size(self):
        """
        Returns:
            The number of positions of the stored rows, one per environment of each row.

        """
        raise NotImplementedError

    @staticmethod
    def _straight_walk(anchors, exists, direction, modulo):
        # a walk moving one row per step: ``exists[:, k - 1]`` tells whether step ``k`` is possible from step ``k - 1``
        backend = ArrayBackend.get_array_backend_from(anchors)
        n_hops = exists.shape[1]
        steps = backend.arange(0, n_hops + 1, device=backend.get_device(anchors))
        if n_hops > 0:
            reached = backend.min(backend.where(exists, steps[None, -1:], steps[None, :-1]), dim=1)
        else:
            reached = anchors * 0
        valid = steps[None, :] <= reached[:, None]
        positions = anchors[:, None] + direction * backend.minimum(steps[None, :], reached[:, None])
        if modulo is not None:
            positions = positions % modulo
        return positions, valid

    @staticmethod
    def _convert_rows(rows, backend, device):
        if rows is None:
            return None
        return ArrayBackend.convert(rows, to='numpy' if backend == 'list' else backend, device=device)
