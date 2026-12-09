import numpy as np

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.batch import Batch
from mushroom_rl.core.dataset import Dataset

from ._impl.layout import EpisodeLayout, StreamLayout
from ._impl.history_state import HistoryState


class StreamDataset(Dataset):
    """
    :class:`Dataset` of the transitions of a single stream of steps, one row per step.

    """
    def __add__(self, other):
        assert not other.is_circular, "Cannot join a circular buffer."
        if len(other) == 0:
            return self.copy()
        if len(self) == 0:
            return other.copy()

        layout, stitched, order, paired = self._layout.concatenate(other._layout, self.last, other.last)

        result = self.create_raw_instance(self._dataset_info)

        result._extras = self._extras + other._extras
        result._data = self._data + other._data
        result._agent_data = (self._agent_data + other._agent_data) if self._agent_data is not None else None
        result._layout = layout
        result._history_state = self._history_state.concatenate(other._history_state, len(self), stitched)

        if order is not None:
            result = result._reordered(order, paired)

        return result

    def __iadd__(self, other):
        assert not other.is_circular, "Cannot join a circular buffer."
        if self._layout.reorders(other._layout, self.last):
            return self + other
        return super().__iadd__(other)

    def append(self, step, info):
        self._layout.append()
        self._store_step(step)
        self._extras.append_step(info)

    def append_batch(self, other):
        assert not other.is_circular, "Cannot append a circular buffer."
        n = len(self)
        self._layout, stitched = self._layout.append_batch(other._layout, self.last)
        self._history_state = self._history_state.concatenate(other._history_state, n, stitched)
        self._data.append_batch(other._data)
        if self._agent_data is not None:
            self._agent_data.append_batch(other._agent_data)

    def clear(self, history_context=None):
        self._layout.clear(self.last)
        if history_context is not None and self._layout.first == EpisodeLayout.Boundary.CONTINUING:
            self._history_state = HistoryState.from_context(self._dataset_info.agent_backend_name,
                                                            self._dataset_info.agent_device, history_context)
        else:
            self._history_state = self._history_state.clear()
        self._clear_rows()

    def get_view(self, index, copy=False):
        dataset = self._view_rows(index, copy, self._layout.standalone_view(index, self._last_array()))
        dataset._history_state = HistoryState(self._dataset_info.agent_backend_name, self._dataset_info.agent_device)

        return dataset

    def flatten(self):
        """
        Returns:
            The dataset as a flat :class:`Dataset`: the dataset itself.

        """
        return self

    def item(self):
        assert len(self) == 1
        return self[0]

    def parse(self, to=None, device=None, get_policy_state=False):
        if to is None:
            to = self._dataset_info.env_backend_name
        arrays = self._convert(self.state, self.action, self.reward, self.next_state, self.absorbing,
                               self.last_or_boundary, to=to, device=device)
        policy_state, next_policy_state = self._parse_policy_state(to, device) if get_policy_state else (None, None)

        return Batch(*arrays, policy_state=policy_state, next_policy_state=next_policy_state)

    def parse_policy_state(self, to=None, device=None):
        backend = self._dataset_info.agent_backend
        if to is None:
            to = self._dataset_info.agent_backend_name
        return self._convert(self.policy_state, self.policy_next_state, to=to, backend=backend, device=device)

    def to_backend(self, backend, device=None):
        """
        Return this dataset converted to the given backend. The converted dataset may share memory with this one.

        Args:
            backend (str): target backend (``'numpy'``, ``'torch'``, or ``'list'``);
            device (str, None): device the converted dataset is placed on, or ``None`` for the default one.

        Returns:
            A new Dataset in the requested backend, or ``self`` if the backend and the device already match.

        Raises:
            NotImplementedError: if converting to ``'list'`` a dataset holding policy states or history entries.

        """
        if self._same_backend(self._dataset_info.env_backend, self._dataset_info.env_device, backend, device) \
                and self._same_backend(self._dataset_info.agent_backend, self._dataset_info.agent_device,
                                       backend, device):
            return self
        if backend == 'list' and (self.is_stateful or len(self._history_state) > 0):
            raise NotImplementedError("Converting policy states or history entries to the list backend is not "
                                      "currently supported.")
        state, action, reward, next_state, absorbing, last = self._convert(
            self.state, self.action, self.reward, self.next_state, self.absorbing, self.last, to=backend, device=device)
        policy_state, policy_next_state = (self._convert(self.policy_state, self.policy_next_state, to=backend,
                                                         backend=self._dataset_info.agent_backend, device=device)
                                           if self.is_stateful else (None, None))
        return Dataset._from_components(state, action, reward, next_state, absorbing, last,
                                        self._layout.to_backend(backend, device),
                                        policy_state=policy_state, policy_next_state=policy_next_state,
                                        extras=self._extras.to_backend(backend, device),
                                        horizon=self._dataset_info.horizon, gamma=self._dataset_info.gamma,
                                        backend=backend, policy_backend=backend, device=device, agent_device=device,
                                        history_state=self._history_state.to_backend(backend, device))

    def select_first_episodes(self, n_episodes):
        assert n_episodes > 0, 'Number of episodes must be greater than zero.'

        backend = self._dataset_info.env_backend
        last = self._last_array()
        ends = self._segment_ends(last) > 0
        flags = ends * 1
        segment = backend.cumsum(flags) - flags
        complete = (last[backend.where(ends)[0]] > 0) * 1
        n_complete = int(backend.sum(complete))
        if n_complete < n_episodes:
            raise IndexError(f"The dataset holds {n_complete} complete episodes, {n_episodes} were requested.")
        kept = (complete > 0) & (backend.cumsum(complete) <= n_episodes)
        rows = backend.where(kept[segment])[0]
        if int(rows[-1]) == len(rows) - 1:
            return self[:len(rows)]
        return self._view_episodes(rows)

    def select_random_samples(self, n_samples):
        assert n_samples >= 0, 'Number of samples must be greater than or equal to zero.'

        if n_samples == 0:
            idxs = np.array([], dtype=int)
        else:
            idxs = np.random.randint(len(self), size=n_samples)

        return self[idxs]

    def get_init_states(self):
        positions, is_episode_start = self._layout.segment_starts(self._last_array())
        x_0 = [self.state[i] for i in ArrayBackend.convert(positions[is_episode_start], to='list')]
        return self._dataset_info.env_backend.from_list(x_0, device=self._dataset_info.env_device)

    def compute_J(self, gamma=1., skip_incomplete=True):
        last = self._last_array()
        reward = self._dataset_info.env_backend.as_array(self.reward, device=self._dataset_info.env_device)

        return self._episode_returns(self._segment_ends(last), reward, last, gamma, skip_incomplete)

    @property
    def last_or_boundary(self):
        ends = self._segment_ends(self._last_array())
        if self._dataset_info.env_backend_name == 'list':
            return list(ends)
        return ends

    @property
    def episodes_length(self):
        last = self._last_array()
        return self._episodes_length(self._segment_ends(last), last)

    @property
    def n_episodes(self):
        return self._data.n_episodes(self._Field.LAST)

    @property
    def n_absorbing_episodes(self):
        return self._data.n_episodes(self._Field.ABSORBING)

    @property
    def n_steps(self):
        return len(self)

    def _reordered(self, order, paired):
        dataset = self.create_raw_instance(self._dataset_info)
        dataset._extras = self._extras.reorder_steps(order)
        dataset._data = self._data.get_view(order, copy=True)
        dataset._agent_data = (self._agent_data.get_view(self._agent_rows(order), copy=True)
                               if self._agent_data is not None else None)
        dataset._layout = self._layout
        dataset._history_state = self._history_state.drop(paired, len(self)).get_view(order, len(self))
        return dataset

    def _view_episodes(self, rows):
        dataset = self._view_rows(rows, False, self._layout.episodes_view(rows, self._last_array()))
        dataset._history_state = HistoryState(self._dataset_info.agent_backend_name, self._dataset_info.agent_device)
        return dataset

    def _parse_policy_state(self, to, device):
        assert self.is_stateful, "The policy state is requested, but the dataset does not store it."
        return self._convert(self.policy_state, self.policy_next_state, to=to,
                             backend=self._dataset_info.agent_backend, device=device)

    def _create_layout(self, dataset_info, n_steps, n_envs):
        assert dataset_info.n_envs == 1, "A flat dataset holds one environment: use VectorizedDataset."
        boundary_shape = self._base_shape if self._base_shape is not None else ()
        return StreamLayout(dataset_info.env_backend_name, boundary_shape, dataset_info.env_device)
