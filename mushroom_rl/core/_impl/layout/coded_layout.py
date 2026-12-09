from mushroom_rl.core.array_backend import ArrayBackend

from ..containers import Container
from .flat_layout import FlatLayout


class CodedLayout(FlatLayout):
    """
    Class for the row structure of a dataset storing the boundary code of every row.

    """
    def __len__(self):
        return len(self._boundary)

    def append(self):
        """
        Append one row: the first-row code on an empty layout and ``NONE`` otherwise.

        """
        self._boundary.append(self._first if len(self) == 0 else int(self.Boundary.NONE))

    def append_rows(self, other):
        """
        Append the rows of another layout with their boundary codes.

        Args:
            other (FlatLayout): the layout to append.

        Returns:
            This layout.

        """
        if len(other) > 0:
            self._boundary.append_batch(other._rows())
        return self

    def reserve(self, capacity):
        """
        Ensure the layout can hold at least ``capacity`` rows.

        Args:
            capacity (int): the number of rows.

        """
        self._boundary.reserve(capacity)

    def view(self, index):
        """
        Copy the selected rows.

        Args:
            index (slice or Array): the rows selected.

        Returns:
            A layout with a copy of the selected rows and their boundary codes.

        """
        return CodedLayout.from_container(self._boundary.get_view(index, copy=True), self.backend_name, self._shape,
                                          self._device)

    def array(self):
        """
        Returns:
            The stored boundary codes as an array.

        """
        return self._backend.as_array(self._boundary.column(), device=self._device)

    def segment_ends(self, last):
        """
        Find the final row of every stored segment.

        Args:
            last: the ``last`` flags of the rows.

        Returns:
            The flags of the final row of every stored segment: every ``last``, every row not followed by its successor,
            and the final row.

        """
        ends = ArrayBackend.get_array_backend_from(last).copy(last)
        if len(ends) > 0:
            ends[:-1][self.array()[1:] > 0] = True
            ends[-1] = True
        return ends

    def segment_starts(self, last):
        """
        Find the first row of every stored segment.

        Args:
            last: the ``last`` flags of the rows.

        Returns:
            The first row of every stored segment, and whether it starts an episode.

        """
        backend = ArrayBackend.get_array_backend_from(last)
        device = backend.get_device(last)
        if len(last) == 0:
            return backend.zeros(0, dtype=int, device=device), backend.zeros(0, dtype=bool, device=device)
        boundary = self.array()
        after = backend.where((last[:-1] > 0) | (boundary[1:] > 0))[0] + 1
        positions = backend.concatenate([backend.zeros(1, dtype=int, device=device), after])
        boundary_code = boundary[positions]
        return positions, boundary_code & int(self.Boundary.CONTINUING) == 0

    def row_starts(self, last):
        """
        Find the rows that start an episode.

        Args:
            last: the ``last`` flags of the rows.

        Returns:
            The flags of the rows that start an episode.

        """
        backend = ArrayBackend.get_array_backend_from(last)
        after_last = backend.concatenate([backend.zeros(1, dtype=bool, device=backend.get_device(last)), last[:-1] > 0])
        boundary = self.array()
        return (boundary & int(self.Boundary.FRESH) > 0) | ((boundary & int(self.Boundary.BREAK) == 0) & after_last)

    def breaks(self):
        """
        Returns:
            Whether each row does not follow the previous row.

        """
        return self.array() & int(self.Boundary.BREAK) > 0

    def to_backend(self, backend, device=None):
        """
        Convert the layout to another backend.

        Args:
            backend (str): the target array backend;
            device (str, None): the target device.

        Returns:
            A new layout holding the same rows and open episodes in the given backend.

        """
        target = ArrayBackend.get_array_backend(backend)
        column = target.zeros(len(self), dtype=target.to_backend_dtype('int8'), device=device)
        if len(self) > 0:
            column[:] = ArrayBackend.convert(self._boundary.column(), to=backend, backend=self._backend, device=device)
        container = Container.from_array([column], device=device, backend=backend)
        shape = (len(self),) if backend != 'list' else ()
        layout = CodedLayout.from_container(container, backend, shape=shape, device=device)
        return self._convert_state(layout, backend, device)

    @classmethod
    def from_array(cls, boundary, backend, device=None, open_heads=None, open_tails=None):
        """
        Build a layout from an array of boundary codes.

        Args:
            boundary (Array): the boundary code of every row;
            backend (str): the array backend of ``boundary``;
            device (str, None): the device of ``boundary``;
            open_heads (Array, None): the rows continuing the open episodes of the dataset this one is appended to; by
                default row 0 when it continues;
            open_tails (Array, None): the rows whose episode the next appended dataset continues; by default the final
                row when its episode is open.

        Returns:
            The layout.

        """
        layout = cls.from_container(Container.from_array([boundary], device=device, backend=backend), backend,
                                    device=device)
        layout._shape = layout._resized(len(layout))
        layout._open_heads, layout._open_tails = open_heads, open_tails
        return layout

    @classmethod
    def from_container(cls, container, backend, shape=(), device=None):
        """
        Build a layout holding the boundary codes of a container.

        Args:
            container (Container): the single-column container of the boundary codes;
            backend (str): the array backend of ``container``;
            shape (tuple, ()): the shape of the boundary column, capacity included;
            device (str, None): the device of ``container``.

        Returns:
            The layout.

        """
        layout = cls.__new__(cls)
        FlatLayout.__init__(layout, backend, shape, device)
        layout._boundary = container
        layout._add_save_attr(_boundary='mushroom')
        return layout

    def _append(self, other, stitched):
        n = len(self)
        self.append_rows(other)
        self._mark_join(n, stitched)
        return self

    def _joined(self, other, stitched):
        n = len(self)
        layout = CodedLayout.from_container(self._boundary + other._rows(), self.backend_name,
                                            self._resized(n + len(other)), self._device)
        layout._mark_join(n, stitched)
        return layout

    def _mark_join(self, n, stitched):
        if stitched:
            self._boundary.column()[n] = int(self.Boundary.NONE)

    def _interleaved(self, tails, heads):
        codes = self.array()
        backend = ArrayBackend.get_array_backend_from(codes)
        is_start = codes > 0
        is_start[0] = True
        segment = backend.cumsum(is_start * 1) - 1
        key = 2 * backend.where(is_start)[0]
        key[segment[heads]] = 2 * tails + 1
        order = backend.argsort(key[segment])
        codes = backend.copy(codes)
        codes[heads] = int(self.Boundary.NONE)
        layout = CodedLayout.from_array(codes[order], self.backend_name, self._device)
        layout._first = self._first
        return layout, order

    def _clear_rows(self):
        self._boundary.clear()

    def _standalone_slice(self, index, last):
        layout = self.view(index)
        start, stop, _ = index.indices(len(self))
        if max(start, stop) > start and start > 0 and self._code(start) & int(self.Boundary.BREAK) == 0:
            layout._boundary.column()[0] = int(self.Boundary.FRESH if bool(last[start - 1])
                                               else self.Boundary.CONTINUING)
        return layout

    def _follow_previous(self, rows):
        return self.array()[rows] & int(self.Boundary.BREAK) == 0

    def _coded_from_array(self, boundary, open_heads=None, open_tails=None):
        return CodedLayout.from_array(boundary, self.backend_name, self._device,
                                      open_heads=open_heads, open_tails=open_tails)

    def _code(self, row):
        return int(self._boundary.column()[row])

    def _rows(self):
        return self._boundary
