from copy import deepcopy

from .container import Container


class ListContainer(Container, backend='list'):
    """
    Growable storage using plain Python lists. It grows without pre-allocation (which allows collecting episodes of
    unbounded/infinite horizon) and can hold ragged or non-array content. Holds an ordered list of equal-length columns
    (one list per column).

    """
    def __init__(self, n_columns, n_envs=None):
        super().__init__('list')

        self._columns = [list() for _ in range(n_columns)]
        self._n_envs = n_envs

        self._add_all_save_attr()

    def __len__(self):
        return len(self._columns[0])

    def __getitem__(self, index):
        return tuple(column[index] for column in self._columns)

    def __setitem__(self, index, values):
        rows = self._check_rows(index)
        for column, value in zip(self._columns, values):
            column[rows] = deepcopy(value)

    def __add__(self, other):
        result = self.create_new_instance(self)

        result._columns = [column + other_column
                           for column, other_column in zip(self._columns, other.data)]

        return result

    def append(self, *values):
        for column, value in zip(self._columns, values):
            column.append(deepcopy(value if self._n_envs is None else value[:self._n_envs]))

    def append_batch(self, other):
        for column, other_column in zip(self._columns, other.data):
            column.extend(deepcopy(other_column))

    def clear(self):
        self._columns = [list() for _ in range(self.n_columns)]

    def reserve(self, capacity):
        pass

    def compact(self, start):
        self._columns = [column[start:] for column in self._columns]

    def get_view(self, index, copy=False):
        view = self.create_new_instance(self)

        if isinstance(index, (int, slice)):
            view._columns = [column[index] for column in self._columns]
        else:
            view._columns = [[column[i] for i in index] for column in self._columns]

        if copy:
            view._columns = deepcopy(view._columns)

        return view

    def column(self, index=None):
        if index is None:
            assert self.n_columns == 1
            index = 0
        return self._columns[index]

    def n_episodes(self, last_index, skip_incomplete=True):
        last = self.column(last_index)

        if len(last) == 0:
            return 0

        n_episodes = sum(1 for value in last if value)

        if not skip_incomplete and not last[-1]:
            n_episodes += 1

        return n_episodes

    @classmethod
    def create_new_instance(cls, dataset=None):
        """
        Creates an empty instance of the dataset and populates essential data structures.

        Args:
            dataset (ListContainer, None): a template dataset to be used to create the new instance.

        Returns:
            A new empty instance of the dataset.

        """
        new_dataset = cls.__new__(cls)
        Container.__init__(new_dataset, 'list')

        new_dataset._columns = None
        new_dataset._n_envs = dataset._n_envs if dataset is not None else None

        new_dataset._add_all_save_attr()

        return new_dataset

    @property
    def data(self):
        return list(self._columns)

    @property
    def n_columns(self):
        return len(self._columns)

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def capacity(self):
        return None

    def _add_all_save_attr(self):
        self._add_save_attr(
            _columns='pickle',
            _n_envs='primitive'
        )

    @classmethod
    def _allocate(cls, shapes, dtypes, device, n_envs):
        return cls(len(shapes), n_envs=n_envs)

    @classmethod
    def _from_array_impl(cls, arrays, device, n_envs):
        dataset = cls.create_new_instance()
        dataset._n_envs = n_envs

        dataset._columns = [list(array) for array in arrays]

        return dataset
