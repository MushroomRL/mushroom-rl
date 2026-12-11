import numbers

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.info_batch import InfoBatch
from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject
from mushroom_rl.core._impl.containers import Container


class StepInfo(MushroomBackendObject):
    """
    Container for the step information an environment returns, turning it into an :class:`InfoBatch` on demand.

    """
    def __init__(self, n_envs, backend, device=None, vectorized=None):
        """
        Constructor.

        Args:
            n_envs (int): number of parallel environments;
            backend (str): name of the array backend the parsed arrays are built in;
            device (str, None): device the parsed arrays are placed on;
            vectorized (bool, None): whether every value of the step information carries the environment dimension
                first. If None, it defaults to ``n_envs > 1``.

        """
        super().__init__(backend, device)

        self._n_envs = n_envs
        self._vectorized = n_envs > 1 if vectorized is None else vectorized

        self._keys = []
        self._masked = []
        self._specs = {}
        self._container = None
        self._last_row = {}
        self._pending = []
        self._n_steps = 0
        self._parsed = None
        self._target_backend_name = None
        self._target_device = None
        self._source = None
        self._mask = None
        self._n_source_steps = None

        self._add_all_save_attr()

    def __add__(self, other):
        """
        Combine two StepInfo objects into a new one.

        Args:
            other (StepInfo): StepInfo which will be combined with this one.

        Returns:
            A new StepInfo holding the content of both, in order.

        """
        info = self.copy()
        info += other

        return info

    def __iadd__(self, other):
        """
        In-place append: extend this object with the content of another StepInfo.

        Args:
            other (StepInfo): StepInfo whose content will be appended.

        """
        assert self._n_envs == other.n_envs

        self._resolve_source()
        other._resolve_source()
        self._materialize()
        other._materialize()

        if not self._same_storage(other):
            self.parse()
            other.parse()

        last_row = {key: row + self._n_steps for key, row in other._last_row.items()}

        for key, spec in other._specs.items():
            if key not in self._specs:
                self._specs[key] = self._converted_spec(spec)

        self._wrap(*self._join(other))
        self._n_steps += other._n_steps
        self._last_row.update(last_row)
        self._parsed = None

        return self

    def append(self, info):
        """
        Append the step information of one step.

        Args:
            info (dict): the information to append, a flat dictionary whose values carry the environment dimension
                first when the information is vectorized. An optional key ``'_<key>'`` holds the boolean mask of
                the environments that reported ``'<key>'`` and is not stored as a key of its own. The entries of a
                key that is not reported, is ``None`` or is masked out are unspecified and masked out in the result
                of :meth:`parse`.

        """
        assert isinstance(info, dict)

        self._resolve_source()

        self._pending.append(info)
        self._n_steps += 1
        self._parsed = None

    def parse(self, to=None):
        """
        Turn the appended step information into an array per key.

        Args:
            to (str, None): backend of the resulting arrays, ``'torch'`` or ``'numpy'``; defaults to the backend
                currently in use.

        Returns:
            An InfoBatch holding an array for every key of the step information and the mask of the reported
            entries. It describes the information as of this call.

        """
        self._resolve_source()
        self._materialize()

        if to is None and self._target_backend_name is not None:
            masks = self._convert(self._mask_columns(), self._target_backend_name, self._target_device)
            values = self._convert(self._columns(), self._target_backend_name, self._target_device)
            self._backend = ArrayBackend.get_array_backend(self._target_backend_name)
            self._device = self._target_device
            self._target_backend_name = None
            self._target_device = None
            self._add_all_save_attr()
            self._specs = {key: self._converted_spec(spec) for key, spec in self._specs.items()}
            self._wrap(values, masks)
            self._parsed = None

        if self._parsed is None:
            self._parsed = InfoBatch(self._columns(), self._mask_columns())

        if to is None or to == self.backend_name:
            return self._parsed

        return InfoBatch(self._convert(self._parsed, to, None), self._convert(self._mask_columns(), to, None))

    def to_backend(self, backend, device=None):
        """
        Copy the step information, to be parsed in another backend.

        Args:
            backend (str): name of the array backend the arrays are built in;
            device (str, None): device the arrays are placed on, or ``None`` for the default one.

        Returns:
            A new StepInfo holding the same content, parsed in the given backend.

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

    def flatten(self, mask=None, n_steps=None):
        """
        Combine the environment dimension of the stored information into the step one, keeping only the entries
        selected by the mask.

        Args:
            mask (Array, None): boolean mask selecting, for every step, the environments to keep; ``None`` keeps
                all of them;
            n_steps (int, None): number of entries the mask selects, counted from ``mask`` when ``None``.

        Returns:
            A single-environment StepInfo holding the selected entries.

        """
        assert self._vectorized

        backend_name = self.backend_name if self._target_backend_name is None \
            else self._target_backend_name
        device = self._device if self._target_backend_name is None else self._target_device

        info = StepInfo(1, backend_name, device)
        info._source = self.copy()
        if mask is None:
            info._n_source_steps = self.n_steps * self._n_envs
        else:
            info._mask = ArrayBackend.convert_mask(mask, to=backend_name, device=info.device)
            info._n_source_steps = n_steps

        return info

    def get_view(self, index, copy=False):
        """
        Select a subset of the stored steps.

        Args:
            index (int, slice, ndarray, tensor): the steps the result should contain;
            copy (bool, False): whether the content should be copied rather than shared.

        Returns:
            A new StepInfo holding only the selected steps.

        """
        if isinstance(index, int):
            index = slice(index, index + 1 if index != -1 else None)

        self.parse()

        info = StepInfo(self._n_envs, self.backend_name, self._device, vectorized=self._vectorized)

        if self._container is None:
            info._n_steps = self._selection_length(index)
        else:
            info._keys = self._keys.copy()
            info._masked = self._masked.copy()
            info._specs = self._specs.copy()
            info._container = self._container.get_view(index, copy)
            info._n_steps = len(info._container)

        info._last_row = {key: info._n_steps - 1 for key in info._keys}

        return info

    def copy(self):
        """
        Returns:
            A new StepInfo holding the same content, sharing the stored arrays.

        """
        info = StepInfo(self._n_envs, self.backend_name, self._device, vectorized=self._vectorized)
        info._keys = self._keys.copy()
        info._masked = self._masked.copy()
        info._specs = self._specs.copy()
        info._container = None if self._container is None else self._container.get_view(slice(None))
        info._last_row = self._last_row.copy()
        info._pending = self._pending.copy()
        info._n_steps = self._n_steps
        info._target_backend_name = self._target_backend_name
        info._target_device = self._target_device
        info._source = self._source
        info._mask = self._mask
        info._n_source_steps = self._n_source_steps

        return info

    def clear(self):
        """
        Drop all the stored information.

        """
        self._keys = []
        self._masked = []
        self._specs = {}
        self._container = None
        self._last_row = {}
        self._pending = []
        self._n_steps = 0
        self._parsed = None
        self._source = None
        self._mask = None
        self._n_source_steps = None

    def drop_before(self, first_step):
        """
        Drop the steps before the given one, forgetting the keys reported only in the dropped steps.

        Args:
            first_step (int): index of the first step to keep.

        """
        assert self._source is None

        first_step = min(first_step, self._n_steps)
        n_built = self._n_steps - len(self._pending)
        dropped = min(first_step, n_built)
        kept = [key for key in self._keys if self._last_row[key] >= dropped]
        values, masks = self._columns(), self._mask_columns()

        self._specs = {key: self._specs[key] for key in kept}
        self._wrap({key: values[key][dropped:] for key in kept},
                   {key: masks[key][dropped:] for key in kept if key in masks})
        self._last_row = {key: self._last_row[key] - dropped for key in kept}
        self._pending = self._pending[first_step - dropped:]
        self._n_steps -= first_step
        self._parsed = None

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def n_steps(self):
        if self._source is not None:
            return self._source_steps()

        return self._n_steps

    def _post_load(self, device):
        self._parsed = None

        if self._target_backend_name is not None:
            target = ArrayBackend.get_array_backend(self._target_backend_name)
            self._target_device = target.resolve_device(device)

    def _add_all_save_attr(self):
        self._add_save_attr(
            _n_envs='primitive',
            _vectorized='primitive',
            _keys='primitive',
            _masked='primitive',
            _specs='primitive',
            _container='mushroom',
            _last_row='primitive',
            _pending=self._backend.get_container_serialization(),
            _n_steps='primitive',
            _parsed='none',
            _target_backend_name='primitive',
            _target_device='none',
            _source='mushroom',
            _mask=self._backend.get_backend_serialization(),
            _n_source_steps='primitive'
        )

    def _same_storage(self, other):
        """
        Check whether another step information is stored in the same backend, on the same device and with the same
        conversion pending.

        Args:
            other (StepInfo): StepInfo to compare with.

        Returns:
            Whether the stored arrays of both objects can be joined as they are.

        """
        if self._target_backend_name is None or self._target_backend_name != other._target_backend_name:
            same_target = self._target_backend_name == other._target_backend_name
        else:
            target = ArrayBackend.get_array_backend(self._target_backend_name)
            same_target = target.same_device(self._target_device, other._target_device)

        return (self._backend is other._backend
                and self._backend.same_device(self._device, other._device)
                and same_target)

    def _columns(self):
        """
        Returns:
            A flat dictionary holding the stored steps of every key.

        """
        if self._container is None:
            return {}

        return dict(zip(self._keys, self._container.data[:len(self._keys)]))

    def _mask_columns(self):
        """
        Returns:
            A flat dictionary holding the stored mask of every key that has one.

        """
        if self._container is None:
            return {}

        return dict(zip(self._masked, self._container.data[len(self._keys):]))

    def _wrap(self, values, masks):
        """
        Store the given columns, replacing the stored ones.

        Args:
            values (dict): a flat dictionary holding the stored steps of every key, all of the same length;
            masks (dict): a flat dictionary holding the stored mask of the keys that have one, of the same length.

        """
        self._keys = list(values)
        self._masked = list(masks)

        if values:
            self._container = Container.from_array(list(values.values()) + list(masks.values()), device=self._device,
                                                   backend=self.backend_name, n_envs=self._row_envs())
        else:
            self._container = None

    def _materialize(self):
        """
        Turn the steps appended since the last call into stored columns.

        """
        if self._pending:
            infos = self._pending
            reported = [self._reported(info) for info in infos]
            n_built = self._n_steps - len(infos)

            for step in reported:
                for key, value in step.items():
                    if key not in self._specs:
                        self._specs[key] = self._spec(value)

            values, masks = self._columns(), self._mask_columns()
            reported_row = self._full_mask(None, True)
            missing_row = self._full_mask(None, False)

            for key, (shape, dtype) in self._specs.items():
                steps = [t for t, step in enumerate(reported) if key in step]
                block = self._stack([step.get(key) for step in reported], shape, dtype)

                if key in masks or len(steps) < len(infos) or (key not in values and n_built > 0) \
                        or any('_' + key in info for info in infos):
                    rows = [missing_row if key not in step else self._on_device(self._row(info['_' + key]))
                            if '_' + key in info else reported_row for info, step in zip(infos, reported)]
                    mask = self._backend.from_list(rows, device=self._device)
                    if n_built > 0:
                        previous = masks[key] if key in masks else self._full_mask(n_built, key in values)
                        mask = self._backend.concatenate([previous, mask])
                    masks[key] = mask

                if n_built > 0:
                    previous = values[key] if key in values \
                        else self._backend.empty((n_built,) + shape, device=self._device, dtype=dtype)
                    block = self._backend.concatenate([previous, block])
                values[key] = block

                if steps:
                    self._last_row[key] = n_built + steps[-1]

            self._wrap(values, masks)
            self._pending = []

    def _stack(self, rows, shape, dtype):
        """
        Args:
            rows (list): the value of a key at each step, ``None`` where the step does not report it;
            shape (tuple): the shape of a value;
            dtype: the data type of a value, ignored by the list backend.

        Returns:
            The values stacked along a new first axis, unspecified where the step does not report the key.

        """
        first = next((row for row in rows if row is not None), None)

        if first is None:
            return self._backend.empty((len(rows),) + shape, device=self._device, dtype=dtype)

        if self._row(first) is not first:
            rows = [row if row is None else self._row(row) for row in rows]

        if any(row is None for row in rows):
            placeholder = type(first)(0) if isinstance(first, numbers.Number) \
                else self._backend.empty(shape, device=self._backend.get_device(first), dtype=dtype)
            rows = [placeholder if row is None else row for row in rows]

        return self._on_device(self._backend.from_list(rows, device=self._device))

    def _row(self, value):
        """
        Args:
            value: a value reported for a step.

        Returns:
            The value restricted to the environments this object holds.

        """
        if self._vectorized and not isinstance(value, numbers.Number) and len(value) > self._n_envs:
            return value[:self._n_envs]

        return value

    def _on_device(self, value):
        """
        Args:
            value: an array of this backend.

        Returns:
            The same array, on the device of this object.

        """
        return self._backend.convert(value, backend=self._backend, device=self._device)

    def _full_mask(self, n_steps, reported):
        """
        Args:
            n_steps (int, None): the number of steps, or ``None`` for the mask of a single step;
            reported (bool): the value of every entry.

        Returns:
            A mask of the given number of steps, filled with ``reported``.

        """
        shape = (self._n_envs,) if self._vectorized else ()
        if n_steps is not None:
            shape = (n_steps,) + shape

        return self._backend.full(shape, reported, device=self._device)

    def _spec(self, value):
        """
        Args:
            value: a value reported for a step.

        Returns:
            The shape and the data type of the row the value is stored as; the data type is ``None`` with the list
            backend.

        """
        if isinstance(value, numbers.Number):
            shape, dtype = (), type(value)
        else:
            shape = self._backend.shape(value)
            dtype = None if self.backend_name == 'list' else value.dtype

        if self._vectorized:
            shape = (self._n_envs,) + shape[1:]

        return self._converted_spec((shape, dtype))

    def _converted_spec(self, spec):
        """
        Args:
            spec (tuple): the shape and the data type of a row, possibly of another backend.

        Returns:
            The same shape, with the data type of this backend; ``None`` with the list backend.

        """
        shape, dtype = spec

        if self.backend_name == 'list':
            return shape, None

        return shape, self._backend.to_backend_dtype(float if dtype is None else dtype)

    def _row_envs(self):
        return self._n_envs if self._vectorized else None

    def _join(self, other):
        """
        Args:
            other (StepInfo): StepInfo whose steps follow the ones of this object, stored in the same backend unless
                its columns can be converted.

        Returns:
            The values and the masks holding, for every key of either object, the steps of this object followed by
            the ones of the other, masked out where an object does not report the key.

        """
        own, own_masks = self._columns(), self._mask_columns()
        theirs = self._convert_from(other._columns(), other._backend)
        their_masks = self._convert_from(other._mask_columns(), other._backend)
        n_own, n_theirs = self._n_steps, other._n_steps

        values, masks = dict(), dict()
        for key in list(own) + [key for key in theirs if key not in own]:
            shape, dtype = self._specs[key]

            first = own[key] if key in own else self._backend.empty((n_own,) + shape, device=self._device, dtype=dtype)
            second = theirs[key] if key in theirs \
                else self._backend.empty((n_theirs,) + shape, device=self._device, dtype=dtype)
            values[key] = self._backend.concatenate([first, second])

            if key in own_masks or key in their_masks or (key not in own and n_own > 0) \
                    or (key not in theirs and n_theirs > 0):
                first = own_masks[key] if key in own_masks else self._full_mask(n_own, key in own)
                second = their_masks[key] if key in their_masks else self._full_mask(n_theirs, key in theirs)
                masks[key] = self._backend.concatenate([first, second])

        return values, masks

    def _convert_from(self, columns, backend):
        """
        Args:
            columns (dict): a flat dictionary of arrays;
            backend (ArrayBackend): the backend of the arrays.

        Returns:
            The same arrays, in the backend and on the device of this object.

        """
        return {key: self._backend.convert(column, backend=backend, device=self._device)
                for key, column in columns.items()}

    def _source_steps(self):
        """
        Returns:
            The number of steps the pending selection of a :meth:`flatten` call holds.

        """
        if self._n_source_steps is None:
            self._n_source_steps = int(ArrayBackend.get_array_backend_from(self._mask).sum(self._mask))

        return self._n_source_steps

    def _resolve_source(self):
        """
        Apply the selection a :meth:`flatten` call recorded, if there is one.

        """
        if self._source is not None:
            values = self._flatten_columns(self._source.parse())
            masks = self._flatten_columns(self._source._mask_columns())

            self._n_steps = self._source_steps()
            self._specs = {key: self._converted_spec((shape[1:], dtype))
                           for key, (shape, dtype) in self._source._specs.items()}
            self._wrap(values, masks)
            self._last_row = {key: self._n_steps - 1 for key in values}
            self._parsed = None
            self._source = None
            self._mask = None
            self._n_source_steps = None

    def _flatten_columns(self, columns):
        """
        Args:
            columns (dict): a flat dictionary of arrays of the source of a :meth:`flatten` call.

        Returns:
            The same arrays, with the environment dimension combined into the step one and only the entries the
            selection of the :meth:`flatten` call keeps.

        """
        if self._mask is None:
            return {key: self._backend.flatten(value) for key, value in columns.items()}

        return {key: self._backend.pack_padded_sequence(value, self._mask) for key, value in columns.items()}

    def _convert(self, columns, to, device):
        """
        Convert stored arrays to another backend.

        Args:
            columns (dict): a flat dictionary of arrays of this backend;
            to (str): name of the array backend the resulting arrays are built in;
            device (str, None): device the resulting arrays are placed on, or ``None`` for the default one.

        Returns:
            A flat dictionary holding the arrays converted to the given backend and device.

        """
        device = ArrayBackend.get_array_backend(to).check_device(device)

        return {key: ArrayBackend.convert(value, to=to, backend=self._backend, device=device)
                for key, value in columns.items()}

    def _selection_length(self, index):
        """
        Count the steps held by a selection.

        Args:
            index (slice, ndarray, tensor): the selection applied to the stored steps.

        Returns:
            The number of steps the selection holds.

        """
        if isinstance(index, slice):
            return len(range(*index.indices(self._n_steps)))

        backend = ArrayBackend.get_array_backend_from(index)
        dtype = getattr(index, 'dtype', None)

        if dtype is not None and dtype == backend.to_backend_dtype(bool):
            return int(backend.sum(index))

        return len(index)

    @staticmethod
    def _reported(info):
        """
        Args:
            info (dict): the information reported at a step.

        Returns:
            The information without its ``None`` values and without the ``'_<key>'`` masks of its keys.

        """
        return {key: value for key, value in info.items()
                if value is not None and not (key.startswith('_') and key[1:] in info)}
