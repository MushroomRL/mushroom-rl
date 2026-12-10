import numbers

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.info_batch import InfoBatch
from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject


class EpisodeInfo(MushroomBackendObject):
    """
    Class for storing data collected once per episode in each environment, such as the information returned on
    reset or the policy parameters drawn by an episodic agent. The data of each environment is kept separate, and it
    is parsed into an :class:`InfoBatch`. An optional key ``'_<key>'`` of an entry holds the boolean mask of the
    environments that reported ``'<key>'`` and is not stored as a key of its own.

    """
    def __init__(self, n_envs, backend, device=None, vectorized=None):
        """
        Constructor.

        Args:
            n_envs (int): number of parallel environments;
            backend (str): name of the array backend the parsed arrays are built in;
            device (str, None): device the parsed arrays are placed on;
            vectorized (bool, None): whether the appended entries cover every environment rather than a single
                one. If None, it defaults to ``n_envs > 1``.

        """
        super().__init__(backend, device)

        self._n_envs = n_envs
        self._vectorized = n_envs > 1 if vectorized is None else vectorized
        self._blocks = self._initial_blocks()
        self._parsed = None
        self._target_backend_name = None
        self._target_device = None

        self._add_save_attr(
            _n_envs='primitive',
            _vectorized='primitive',
            _blocks=self._backend.get_container_serialization(),
            _parsed='none',
            _target_backend_name='primitive',
            _target_device='none'
        )

    def __add__(self, other):
        """
        Combine two EpisodeInfo objects into a new one.

        Args:
            other (EpisodeInfo): EpisodeInfo which will be combined with this one.

        Returns:
            A new EpisodeInfo holding the episodes of both, environment by environment.

        """
        info = self.copy()
        info += other

        return info

    def __iadd__(self, other):
        """
        In-place append: extend every environment's episodes with the ones of another EpisodeInfo.

        Args:
            other (EpisodeInfo): EpisodeInfo whose episodes will be appended.

        """
        assert self.n_envs == other.n_envs

        if self._vectorized:
            for block in other._blocks:
                self._blocks[0] += block
        else:
            self._blocks += [block.copy() for block in other._blocks]
        self._parsed = None

        return self

    def __len__(self):
        return sum(self._chunk_size(indices) for block in self._blocks for _, indices in block)

    def append(self, entry, mask=None, n_selected=None):
        """
        Append the entries of the environments the mask selects, or a single entry when no mask is given.

        Args:
            entry (dict): the entry to append, with values covering every environment when a mask is given and
                belonging to the only environment otherwise;
            mask (Array, None): boolean mask selecting the environments to append for;
            n_selected (int, None): the number of environments the mask selects, when known; with the torch backend,
                the entries are then appended without synchronizing with the host.

        """
        if mask is None:
            self._append_chunk(entry, None)
        else:
            self._append_masked(entry, mask, n_selected)

        self._parsed = None

    def parse(self):
        """
        Turn the appended episodes into an array per key.

        Returns:
            An InfoBatch holding an array for every key of the episode information, with the environments one after
            the other, and the mask of the reported entries.

        """
        if self._parsed is None:
            values, masks = self._parse_rows()

            if self._target_backend_name is not None:
                values = self._convert(values)
                masks = self._convert(masks)

            self._parsed = InfoBatch(values, masks)

        return self._parsed

    def to_backend(self, backend, device=None):
        """
        Copy the episode information, to be parsed in another backend.

        Args:
            backend (str): name of the array backend the parsed arrays are built in;
            device (str, None): device the parsed arrays are placed on, or ``None`` for the default one.

        Returns:
            A new EpisodeInfo holding the same episodes, parsed in the given backend.

        """
        info = self.copy()
        device = ArrayBackend.get_array_backend(backend).check_device(device)

        if backend != self.backend_name or not self._backend.same_device(device, self._device):
            info._target_backend_name = backend
            info._target_device = device
        else:
            info._target_backend_name = None
            info._target_device = None

        return info

    def select(self, index):
        """
        Select episodes of a single-environment EpisodeInfo.

        Args:
            index (Array): the episode placed at every position.

        Returns:
            A new EpisodeInfo holding the selected episodes, in the given order.

        """
        assert self.n_envs == 1, "Only the episodes of a single environment can be selected."
        values, masks = self._parse_rows()
        entry = {key: self._select(value, index) for key, value in values.items()}
        entry.update({'_' + key: self._select(mask, index) for key, mask in masks.items()})

        info = self.empty()
        info._target_backend_name = self._target_backend_name
        info._target_device = self._target_device
        info._append_chunk(entry, self._backend.zeros(len(index), dtype=int, device=self._device))

        return info

    def flatten(self):
        """
        Returns:
            A single-environment EpisodeInfo holding the episodes of every environment, one after the other.

        """
        info = EpisodeInfo(1, self.backend_name, self._device, vectorized=False)
        info._target_backend_name = self._target_backend_name
        info._target_device = self._target_device
        info._blocks = [block.copy() for block in self._blocks if block]

        return info

    def empty(self):
        """
        Returns:
            A new EpisodeInfo holding no episodes, shaped like this one.

        """
        return EpisodeInfo(self.n_envs, self.backend_name, self._device, vectorized=self._vectorized)

    def copy(self):
        """
        Returns:
            A new EpisodeInfo holding the same episodes.

        """
        info = self.empty()
        info._blocks = [block.copy() for block in self._blocks]
        info._target_backend_name = self._target_backend_name
        info._target_device = self._target_device

        return info

    def clear(self):
        """
        Drop the episodes of every environment.

        """
        self._blocks = self._initial_blocks()
        self._parsed = None

    @property
    def n_envs(self):
        return self._n_envs

    def _post_load(self, device):
        if self._target_backend_name is not None:
            target = ArrayBackend.get_array_backend(self._target_backend_name)
            self._target_device = target.resolve_device(device)

    def _initial_blocks(self):
        """
        Returns:
            The blocks of an empty EpisodeInfo: a single one when the entries are vectorized, none otherwise.

        """
        return [[]] if self._vectorized else []

    def _append_masked(self, entry, mask, n_selected):
        """
        Append the entries of the environments the mask selects.

        Args:
            entry (dict): the entry covering every environment;
            mask (Array): boolean mask selecting the environments to append for;
            n_selected (int, None): the number of environments the mask selects, when known.

        """
        mask = ArrayBackend.convert_mask(mask, to=self.backend_name, device=self._device)
        indices = ArrayBackend.get_array_backend_from(mask).nonzero(mask, size=n_selected)

        if len(indices) > 0:
            self._append_chunk({key: self._select(value, indices) for key, value in entry.items()}, indices)

    def _append_chunk(self, entry, indices):
        """
        Store an appended entry: in the only block when the entries are vectorized, in a new block otherwise.

        Args:
            entry (dict): the entry, restricted to the selected environments when ``indices`` is given;
            indices (Array, None): the environments the rows of the entry belong to, or ``None`` for a single
                entry of the first environment.

        """
        if self._vectorized:
            self._blocks[0].append((entry, indices))
        else:
            self._blocks.append([(entry, indices)])

    def _chunks(self):
        """
        Returns:
            The stored chunks, as ``(entry, indices)`` pairs, block after block.

        """
        return [chunk for block in self._blocks for chunk in block]

    def _write_chunk(self, values, masks, reported, entry, indices, offset, n_rows):
        """
        Write the rows of a chunk into the parsed arrays, allocating the array of a key met for the first time.

        Args:
            values (dict): the parsed values;
            masks (dict): the parsed masks of the keys that are not reported in every row;
            reported (dict): the reported values of the chunk;
            entry (dict): the entry of the chunk;
            indices (Array, None): the environments the rows of the chunk belong to, or ``None`` for a single entry;
            offset (int): the position of the first row of the chunk;
            n_rows (int): the number of parsed rows.

        """
        size = self._chunk_size(indices)

        for key, value in reported.items():
            if key not in values:
                shape, dtype = self._row_spec(value, indices)
                values[key] = self._backend.empty((n_rows,) + shape, device=self._device, dtype=dtype)

            if indices is None:
                values[key][offset] = value
                if key in masks:
                    masks[key][offset] = entry.get('_' + key, True)
            else:
                values[key][offset:offset + size] = value
                if key in masks:
                    masks[key][offset:offset + size] = entry['_' + key] if '_' + key in entry \
                        else self._backend.full((size,), True, device=self._device)

    def _parse_rows(self):
        """
        Returns:
            The parsed values and the masks of the keys that are not reported in every row, in the backend and on the
            device the episodes are stored in.

        """
        chunks = [(self._reported(entry), entry, indices) for entry, indices in self._chunks()]
        n_rows = sum(self._chunk_size(indices) for _, _, indices in chunks)

        keys = list()
        for reported, _, _ in chunks:
            keys += [key for key in reported if key not in keys]

        values = dict()
        masks = {key: self._backend.full((n_rows,), False, device=self._device) for key in keys
                 if any(key not in reported or '_' + key in entry for reported, entry, _ in chunks)}

        offset = 0
        for reported, entry, indices in chunks:
            self._write_chunk(values, masks, reported, entry, indices, offset, n_rows)
            offset += self._chunk_size(indices)

        order = self._parse_order()
        if order is not None:
            values = {key: self._select(value, order) for key, value in values.items()}
            masks = {key: self._select(mask, order) for key, mask in masks.items()}

        return values, masks

    def _parse_order(self):
        """
        Returns:
            The positions of the stored rows, taken chunk after chunk, in parsing order: within each block, the
            environments one after the other, each with its rows in the order they were appended. ``None`` when the
            stored order already is the parsing order.

        """
        order = None
        all_indices = [indices for _, indices in self._chunks() if indices is not None]

        if all_indices:
            backend = ArrayBackend.get_array_backend_from(all_indices[0])
            single = backend.zeros(1, dtype=int, device=backend.get_device(all_indices[0]))

            orders = list()
            offset = 0
            for block in self._blocks:
                if block:
                    envs = backend.concatenate([single if indices is None else indices for _, indices in block])
                    orders.append(backend.argsort(envs) + offset)
                    offset += len(envs)

            order = backend.concatenate(orders)

        return order

    def _convert(self, columns):
        """
        Args:
            columns (dict): a flat dictionary of parsed arrays.

        Returns:
            The same arrays, in the backend and on the device the episode information is parsed in.

        """
        return {key: ArrayBackend.convert(value, to=self._target_backend_name, backend=self._backend,
                                          device=self._target_device) for key, value in columns.items()}

    def _row_spec(self, value, indices):
        """
        Args:
            value: a reported value of an entry;
            indices (Array, None): the environments the rows of the entry belong to, or ``None`` for a single entry.

        Returns:
            The shape and the data type of the value of a single row; the data type is ``None`` with the list backend.

        """
        if isinstance(value, numbers.Number):
            shape, dtype = (), type(value)
        else:
            shape = self._backend.shape(value) if indices is None else self._backend.shape(value)[1:]
            dtype = None if self.backend_name == 'list' else value.dtype

        if self.backend_name == 'list':
            return shape, None

        return shape, self._backend.to_backend_dtype(dtype)

    @staticmethod
    def _chunk_size(indices):
        return 1 if indices is None else len(indices)

    @staticmethod
    def _reported(entry):
        """
        Args:
            entry (dict): an appended entry.

        Returns:
            The entry without its ``None`` values and without the ``'_<key>'`` masks of its keys.

        """
        return {key: value for key, value in entry.items()
                if value is not None and not (key.startswith('_') and key[1:] in entry)}

    @staticmethod
    def _select(value, indices):
        """
        Args:
            value (list, Array): a value with one element per row;
            indices (Array): the positions of the rows to select.

        Returns:
            The selected rows, in the same type as ``value``.

        """
        backend = ArrayBackend.get_array_backend_from(value)

        if backend.get_backend_name() == 'list':
            return [value[row] for row in indices.tolist()]

        device = backend.get_device(value)
        return value[backend.convert(indices, device=device)]
