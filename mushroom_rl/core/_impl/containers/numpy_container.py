import numpy as np

from .container import Container


class NumpyContainer(Container, backend='numpy'):
    """
    Preallocated storage using numpy arrays. Holds an ordered list of equal-length columns (one array per column), each
    independently shaped and typed, plus a shared length counter.

    """
    def __init__(self, shapes, dtypes, n_envs=None):
        super().__init__('numpy')

        self._arrays = [np.empty(shape, dtype=dtype) for shape, dtype in zip(shapes, dtypes)]
        self._n_envs = n_envs
        self._len = 0

        self._add_all_save_attr()

    def __len__(self):
        return self._len

    def __getitem__(self, index):
        rows = self._resolve_rows(index)
        if rows is None:
            return tuple(array[:self._len][index] for array in self._arrays)
        return tuple(array[rows] for array in self._arrays)

    def __setitem__(self, index, values):
        rows = self._check_rows(index)
        for array, value in zip(self._arrays, values):
            array[rows] = value

    def __add__(self, other):
        result = self.create_new_instance(self)

        result._arrays = [np.concatenate((array[:self._len], other_array[:len(other)]))
                          for array, other_array in zip(self._arrays, other._arrays)]
        result._len = self._len + len(other)

        return result

    def append(self, *values):
        i = self._len
        for array, value in zip(self._arrays, values):
            array[i] = value if self._n_envs is None or np.isscalar(value) else value[:self._n_envs]
        self._len += 1

    def append_batch(self, other):
        n = len(other)
        i = self._len
        assert i + n <= self.capacity
        for array, column in zip(self._arrays, other.data):
            array[i:i + n] = column
        self._len += n

    def clear(self):
        self._arrays = [np.empty_like(array) for array in self._arrays]
        self._len = 0

    def reserve(self, capacity):
        if capacity > self.capacity:
            new_arrays = list()
            for array in self._arrays:
                buffer = np.empty((capacity,) + array.shape[1:], dtype=array.dtype)
                buffer[:self._len] = array[:self._len]
                new_arrays.append(buffer)
            self._arrays = new_arrays

    def compact(self, start):
        n = self._len - start
        for array in self._arrays:
            array[:n] = array[start:start + n]
        self._len = n

    def get_view(self, index, copy=False):
        view = self.create_new_instance(self)

        if copy:
            view._arrays = list()
            new_len = 0
            for array in self._arrays:
                sliced = array[:self._len][index, ...]
                buffer = np.empty((max(len(array), len(sliced)), *array.shape[1:]), dtype=array.dtype)
                new_len = sliced.shape[0]
                buffer[:new_len] = sliced
                view._arrays.append(buffer)
            view._len = new_len
        else:
            view._arrays = [array[:self._len][index, ...] for array in self._arrays]
            view._len = view._arrays[0].shape[0]

        return view

    def column(self, index=None):
        if index is None:
            assert self.n_columns == 1
            index = 0
        return self._arrays[index][:self._len]

    def n_episodes(self, last_index, skip_incomplete=True):
        last = self.column(last_index)

        if len(last) == 0:
            return 0

        n_episodes = last.sum()

        if not skip_incomplete and not last[-1]:
            n_episodes += 1

        return n_episodes

    @classmethod
    def create_new_instance(cls, dataset=None):
        """
        Creates an empty instance of the dataset and populates essential data structures.

        Args:
            dataset (NumpyContainer, None): a template dataset to be used to create the new instance.

        Returns:
            A new empty instance of the dataset.

        """
        new_dataset = cls.__new__(cls)
        Container.__init__(new_dataset, 'numpy')

        new_dataset._arrays = None
        new_dataset._n_envs = dataset._n_envs if dataset is not None else None
        new_dataset._len = None

        new_dataset._add_all_save_attr()

        return new_dataset

    @property
    def data(self):
        return [array[:self._len] for array in self._arrays]

    @property
    def n_columns(self):
        return len(self._arrays)

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def capacity(self):
        return self._arrays[0].shape[0]

    def _add_all_save_attr(self):
        self._add_save_attr(
            _arrays='numpy',
            _n_envs='primitive',
            _len='primitive'
        )

    @classmethod
    def _allocate(cls, shapes, dtypes, device, n_envs):
        return cls(shapes, dtypes, n_envs=n_envs)

    @classmethod
    def _from_array_impl(cls, arrays, device, n_envs):
        dataset = cls.create_new_instance()
        dataset._n_envs = n_envs

        dataset._arrays = [array if isinstance(array, np.ndarray) else array.numpy() for array in arrays]
        dataset._len = len(dataset._arrays[0])

        return dataset
