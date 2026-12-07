import math

from enum import IntEnum

from mushroom_rl.core.mushroom_object import MushroomObject
from mushroom_rl.core.array_backend import ArrayBackend

from ._impl.containers import Container


class DataBuffer(MushroomObject):
    """
    Base class for the storage of the transitions collected while an agent interacts with an environment.

    """
    class _Field(IntEnum):
        STATE = 0
        ACTION = 1
        REWARD = 2
        NEXT_STATE = 3
        ABSORBING = 4
        LAST = 5

    class _PolicyField(IntEnum):
        POLICY_STATE = 0
        POLICY_NEXT_STATE = 1

    def __init__(self, dataset_info, n_steps=None, n_episodes=None, core_counts_episodes=False):
        """
        Constructor. Exactly one of ``n_steps`` and ``n_episodes`` must be given; it sizes the preallocated
        containers (the list backend grows on demand instead).

        Args:
            dataset_info (DatasetInfo): the static information used to build the buffer;
            n_steps (int, None): number of steps the buffer is allocated for;
            n_episodes (int, None): number of episodes the buffer is allocated for;
            core_counts_episodes (bool, False): whether the collecting core counts episodes, which needs a
                slightly larger preallocation.

        """
        assert (n_steps is not None and n_episodes is None) or (n_steps is None and n_episodes is not None)

        self._dataset_info = dataset_info

        vectorized = dataset_info.n_envs > 1
        n_envs = (min(n_episodes, dataset_info.n_envs) if n_episodes else dataset_info.n_envs) if vectorized else None

        self._base_shape = self._compute_base_shape(dataset_info, n_steps, n_episodes, core_counts_episodes)

        env_shapes, env_dtypes = self._env_specs(dataset_info, self._base_shape)
        self._data = Container.create(dataset_info.env_backend_name, env_shapes, env_dtypes, dataset_info.env_device,
                                      n_envs)

        if dataset_info.policy_state_shape is not None:
            policy_shapes, policy_dtypes = self._policy_specs(dataset_info, self._base_shape)
            # the policy state lives in the agent backend, but a list (infinite-horizon) env keeps it growable
            agent_backend_name = 'list' if dataset_info.env_backend_name == 'list' else dataset_info.agent_backend_name
            self._agent_data = Container.create(agent_backend_name, policy_shapes, policy_dtypes,
                                                dataset_info.agent_device, n_envs)
        else:
            self._agent_data = None

        self._layout = self._create_layout(dataset_info, n_steps, n_envs)

    def __len__(self):
        return len(self._data)

    def clear(self, history_context=None):
        """
        Clear the buffer.

        Args:
            history_context (HistoryContext, None): the history stream content around the most recent step; when the
                next row continues the cleared ones, its window is rebuilt from it.

        """
        raise NotImplementedError

    def to_backend(self, backend, device=None):
        """
        Return this buffer converted to the given backend. The converted buffer may share memory with this one.

        Args:
            backend (str): target backend (``'numpy'``, ``'torch'``, or ``'list'``);
            device (str, None): device the converted buffer is placed on, or ``None`` for the default one.

        Returns:
            A new buffer in the requested backend, or ``self`` if the backend and the device already match.

        """
        raise NotImplementedError

    def walk_back(self, anchors, n_hops, last=None):
        """
        Walk back from each anchor along its episode.

        Args:
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk;
            last (None): the flags of the final row of every stored segment; by default the ones of this dataset. The
                walk runs on their backend and device.

        Returns:
            The ``(positions, valid)`` arrays of shape ``(len(anchors), n_hops + 1)``: column ``k`` holds the row
            reached after ``k`` steps, column 0 the anchor, and whether that step is stored. A missing step holds the
            last row reached.

        """
        return self._layout.walk_back(self._walk_last() if last is None else last, anchors, n_hops)

    def walk_forward(self, anchors, n_hops, last=None):
        """
        Walk forward from each anchor along its episode.

        Args:
            anchors (Array): the starting row of each walk;
            n_hops (int): the number of steps to walk;
            last (None): the flags of the final row of every stored segment, as in :meth:`walk_back`.

        Returns:
            The ``(positions, valid)`` arrays, as in :meth:`walk_back`.

        """
        return self._layout.walk_forward(self._walk_last() if last is None else last, anchors, n_hops)

    @property
    def state(self):
        return self._data.column(self._Field.STATE)

    @property
    def action(self):
        return self._data.column(self._Field.ACTION)

    @property
    def reward(self):
        return self._data.column(self._Field.REWARD)

    @property
    def next_state(self):
        return self._data.column(self._Field.NEXT_STATE)

    @property
    def absorbing(self):
        return self._data.column(self._Field.ABSORBING)

    @property
    def last(self):
        return self._data.column(self._Field.LAST)

    @property
    def policy_state(self):
        return self._agent_data.column(self._PolicyField.POLICY_STATE)

    @property
    def policy_next_state(self):
        return self._agent_data.column(self._PolicyField.POLICY_NEXT_STATE)

    @property
    def n_steps(self):
        """
        Returns:
            The number of steps stored in the buffer.

        """
        raise NotImplementedError

    @property
    def backend(self):
        return self._dataset_info.env_backend

    @property
    def is_stateful(self):
        return self._agent_data is not None

    @property
    def is_circular(self):
        """
        Whether the dataset is a circular buffer.

        """
        return False

    @property
    def is_vectorized(self):
        """
        Whether the dataset holds the steps of parallel environments on a grid, with a mask of the active steps.

        """
        return False

    def _last_array(self):
        return self._dataset_info.env_backend.as_array(self.last, device=self._dataset_info.env_device)

    def _absorbing_array(self):
        return self._dataset_info.env_backend.as_array(self.absorbing, device=self._dataset_info.env_device)

    def _segment_ends(self, last):
        return self._layout.segment_ends(last)

    def _walk_last(self):
        return self._segment_ends(self._last_array())

    def _create_layout(self, dataset_info, n_steps, n_envs):
        raise NotImplementedError

    def _store_step(self, step):
        self._data.append(*step[:len(self._Field)])
        if self._agent_data is not None:
            self._agent_data.append(*step[len(self._Field):])

    def _convert(self, *arrays, to='numpy', backend=None, device=None):
        backend = backend if backend is not None else self._dataset_info.env_backend
        if to == 'numpy':
            ArrayBackend.get_array_backend(to).check_device(device)
            return backend.arrays_to_numpy(*arrays)
        elif to == 'torch':
            return backend.arrays_to_torch(*arrays, device=device)
        elif to == 'list':
            ArrayBackend.get_array_backend(to).check_device(device)
            return backend.arrays_to_list(*arrays)
        else:
            raise NotImplementedError

    def _add_all_save_attr(self):
        self._add_save_attr(
            _data='mushroom',
            _agent_data='mushroom',
            _layout='mushroom',
            _base_shape='primitive',
            _dataset_info='mushroom'
        )

    @staticmethod
    def _compute_base_shape(dataset_info, n_steps, n_episodes, core_counts_episodes):
        if dataset_info.env_backend_name == 'list':
            return None

        if n_steps is not None:
            return (n_steps,)
        assert math.isfinite(dataset_info.horizon)
        return (dataset_info.horizon * n_episodes,)

    @staticmethod
    def _env_specs(dataset_info, base_shape):
        backend = dataset_info.env_backend
        base = base_shape if base_shape is not None else ()
        state_shape = base + dataset_info.state_shape
        action_shape = base + dataset_info.action_shape

        shapes = [state_shape, action_shape, base, state_shape, base, base]
        dtypes = [backend.to_backend_dtype(dataset_info.state_dtype),
                  backend.to_backend_dtype(dataset_info.action_dtype),
                  backend.to_backend_dtype(float),
                  backend.to_backend_dtype(dataset_info.state_dtype),
                  backend.to_backend_dtype(bool),
                  backend.to_backend_dtype(bool)]
        return shapes, dtypes

    @staticmethod
    def _policy_specs(dataset_info, base_shape):
        backend = dataset_info.agent_backend
        base = base_shape if base_shape is not None else ()
        policy_shape = base + dataset_info.policy_state_shape

        shapes = [policy_shape, policy_shape]
        dtypes = [backend.to_backend_dtype(float), backend.to_backend_dtype(float)]
        return shapes, dtypes

    @staticmethod
    def _same_backend(backend, stored_device, backend_name, device):
        return backend.get_backend_name() == backend_name and backend.same_device(device, stored_device)
