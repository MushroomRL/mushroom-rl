import numpy as np
import torch

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.databuffer import DataBuffer
from mushroom_rl.core.databuffer_info import DataBufferInfo
from mushroom_rl.core.extra_info import ExtraInfo

from ._impl.containers import Container
from ._impl.layout import StreamLayout
from ._impl.history_state import HistoryState

from mushroom_rl.utils.episodes import split_episodes


class Dataset(DataBuffer):
    """
    Collection of the transitions gathered while an agent interacts with an environment. The data is split into
    two backend-aware groups:

    - The environment data (state, action, reward, next state, absorbing and last flags), kept in the
      environment backend;
    - The agent data (policy state and next policy state), kept in the agent backend so that it
      never needs a per-step conversion. Not created when the agent is stateless.

    Step info, episode info and the per-episode policy parameters (``theta``) are stored alongside
    the transitions.

    """
    def __new__(cls, dataset_info=None, *args, **kwargs):
        if cls is not Dataset:
            return super().__new__(cls)
        if dataset_info is not None and dataset_info.n_envs > 1:
            return super().__new__(VectorizedDataset)
        return super().__new__(StreamDataset)

    def __init__(self, dataset_info, n_steps=None, n_episodes=None, core_counts_episodes=False):
        """
        Constructor. Exactly one of ``n_steps`` and ``n_episodes`` must be given; it sizes the preallocated
        containers (the list backend grows on demand instead).

        Args:
            dataset_info (DataBufferInfo): the static information used to build the dataset;
            n_steps (int, None): number of steps the dataset is allocated for;
            n_episodes (int, None): number of episodes the dataset is allocated for;
            core_counts_episodes (bool, False): whether the collecting core counts episodes, which needs a
                slightly larger preallocation.

        """
        super().__init__(dataset_info, n_steps, n_episodes, core_counts_episodes)

        info_n_envs = min(n_episodes, dataset_info.n_envs) if n_episodes else dataset_info.n_envs
        vectorized = dataset_info.n_envs > 1
        self._extras = ExtraInfo(info_n_envs, dataset_info.env_backend_name, dataset_info.env_device,
                                 vectorized=vectorized, theta_backend=dataset_info.agent_backend_name,
                                 theta_device=dataset_info.agent_device)
        self._history_state = HistoryState(dataset_info.agent_backend_name, dataset_info.agent_device)

        self._add_all_save_attr()

    def __getitem__(self, index):
        if isinstance(index, (slice, np.ndarray, torch.Tensor)):
            return self.get_view(index)
        elif isinstance(index, int) and index < len(self._data):
            return self._data[index]
        else:
            raise IndexError

    def __add__(self, other):
        raise NotImplementedError

    def __iadd__(self, other):
        assert not other.is_circular, "Cannot join a circular buffer."
        if len(other) == 0:
            return self
        if len(self) == 0:
            return other.copy()

        capacity = self._data.capacity
        if capacity is not None and len(self) + len(other) > capacity:
            return self + other

        self.append_batch(other)
        self._extras += other._extras

        return self

    def append(self, step, info):
        raise NotImplementedError

    def append_batch(self, other):
        """
        Append the transitions of another dataset in place without copying data. Only the transition data is
        merged (env data and policy state); the step information, the per-episode information and the policy
        parameters are not updated.

        Args:
            other (Dataset): dataset whose transitions will be appended.

        Raises:
            AssertionError: if ``other`` is a circular buffer.

        """
        raise NotImplementedError

    def reserve(self, capacity):
        """
        Ensure the dataset can hold at least ``capacity`` transitions, reallocating a larger buffer and copying
        the stored transitions across when needed. It is a no-op when the buffer is already large enough or
        unbounded (list backend).

        Args:
            capacity (int): the minimum number of transitions the dataset must be able to hold.

        """
        self._data.reserve(capacity)
        if self._agent_data is not None:
            self._agent_data.reserve(capacity)
        self._layout.reserve(capacity)

    def append_episode_info(self, info, mask=None, n_reset=None):
        """
        Append the information an environment reported when resetting.

        Args:
            info (dict): the information the reset reported;
            mask (Array, None): boolean mask selecting the environments that were reset;
            n_reset (int, None): number of environments reset in ``mask``, counted from ``mask`` when ``None``.

        """
        self._extras.append_episode(info, mask, n_reset)

    def append_theta(self, theta):
        """
        Append the policy parameters of the episode that is starting.

        Args:
            theta (Array): the policy parameters.

        """
        self._extras.append_theta(theta)

    def clear(self, history_context=None):
        """
        Clear the dataset.

        Args:
            history_context (HistoryContext, None): the history stream content around the most recent step; when the
                next row continues the cleared ones, its window is rebuilt from it.

        """
        raise NotImplementedError

    def get_info(self, field, index=None):
        if index is None:
            return self.info[field]
        else:
            return self.info[field][index]

    def get_view(self, index, copy=False):
        """
        Select a subset of the transitions. The selection is a new standalone dataset: it does not continue any
        episode of the original one. A contiguous subset keeps the episode structure of the selected transitions.

        Args:
            index (slice or Array): the transitions to select;
            copy (bool, False): whether the returned dataset owns a copy of the selected data.

        Returns:
            The dataset of the selected transitions.

        """
        raise NotImplementedError

    def flatten(self):
        """
        Returns:
            The dataset as a flat :class:`Dataset`.

        """
        raise NotImplementedError

    def item(self):
        raise NotImplementedError

    def parse(self, to=None, device=None, get_policy_state=False):
        """
        Return the dataset as a batch of arrays. The returned ``last`` flags mark the final row of every stored
        segment: every episode end, every row whose successor is not stored right after it, and the final row.

        Args:
            to (str, None):  the backend to be used for the returned arrays. By default, the dataset backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one;
            get_policy_state (bool, False): whether the batch also holds the policy state and policy next state
                arrays.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` holding the state, action, reward, next state, absorbing and
            last arrays and, when requested, the policy states.

        Raises:
            AssertionError: if the policy state is requested from a dataset that does not store it.

        """
        raise NotImplementedError

    def parse_policy_state(self, to=None, device=None):
        """
        Return the policy state arrays of the dataset.

        Args:
            to (str, None): the backend to be used for the returned arrays. By default, the policy's backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one.

        Returns:
            A tuple containing the policy state and policy next state arrays.

        """
        raise NotImplementedError

    def contiguous(self):
        """
        Reorder the rows so that every episode continued across a join (``+`` or ``+=``) follows its past rows. The
        open episodes of each joined dataset pair, in order, with the continuing episodes of the next one; the other
        rows keep their order.

        Returns:
            The reordered dataset, or this dataset when no join has episodes to pair.

        Raises:
            ValueError: if a joined dataset continues a number of episodes different from the number left open before
            it.

        """
        dataset, _ = self._glued()
        return dataset

    def select_first_episodes(self, n_episodes):
        """
        Return the first ``n_episodes`` episodes in the provided dataset.

        Args:
            n_episodes (int): the number of episodes to pick from the dataset;

        Returns:
            A subset of the dataset containing the first ``n_episodes`` episodes.

        Raises:
            IndexError: if the dataset holds fewer than ``n_episodes`` complete episodes.

        """
        raise NotImplementedError

    def select_random_samples(self, n_samples):
        """
        Return the randomly picked desired number of samples in the provided
        dataset.

        Args:
            n_samples (int): the number of samples to pick from the dataset.

        Returns:
            A subset of the dataset containing randomly picked ``n_samples``
            samples.

        """
        raise NotImplementedError

    def get_init_states(self):
        """
        Get the initial states of a dataset

        Returns:
            An array of initial states of the considered dataset.

        """
        raise NotImplementedError

    def compute_J(self, gamma=1., skip_incomplete=True):
        """
        Compute the cumulative discounted reward of each episode in the dataset.

        Args:
            gamma (float, 1.): discount factor;
            skip_incomplete (bool, True): whether to leave out the trailing episode when the dataset ends before
                it does.

        Returns:
            The cumulative discounted reward of each episode in the dataset.

        """
        raise NotImplementedError

    def compute_metrics(self, gamma=1.):
        """
        Compute the metrics of each complete episode in the dataset.

        Args:
            gamma (float, 1.): the discount factor.

        Returns:
            A dictionary with the number of completed episodes under ``n_episodes`` and, unless that number is
            zero, the minimum, maximum, mean and median return reached in an episode under ``min_J``, ``max_J``,
            ``mean_J`` and ``median_J``.

        """
        J = self.compute_J(gamma)

        if len(J) > 0:
            median = self._dataset_info.env_backend.median(J)
            return dict(min_J=J.min(), max_J=J.max(), mean_J=J.mean(), median_J=median, n_episodes=len(J))
        else:
            return dict(n_episodes=0)

    @classmethod
    def generate(cls, mdp_info, agent_info, n_steps=None, n_episodes=None, core_counts_episodes=False):
        """
        Build an empty dataset collecting the steps of one environment of the given MDP.

        Args:
            mdp_info (MDPInfo): information about the MDP;
            agent_info (AgentInfo): information about the agent;
            n_steps (int, None): the number of steps to preallocate;
            n_episodes (int, None): the number of episodes to preallocate;
            core_counts_episodes (bool, False): whether the collection is counted in episodes.

        Returns:
            The empty dataset.

        """
        dataset_info = cls._create_info(mdp_info, agent_info).flat()

        return cls(dataset_info, n_steps, n_episodes, core_counts_episodes)

    @classmethod
    def create_raw_instance(cls, dataset_info=None):
        """
        Creates an empty instance of the Dataset and populates essential data structures

        Args:
            dataset_info (DataBufferInfo, None): the static information of the new instance.

        Returns:
            A new empty instance of the dataset.

        """
        new_dataset = cls.__new__(cls)

        new_dataset._dataset_info = dataset_info

        new_dataset._base_shape = None
        new_dataset._extras = None
        new_dataset._data = None
        new_dataset._agent_data = None
        new_dataset._layout = None
        new_dataset._history_state = None

        new_dataset._add_all_save_attr()

        return new_dataset

    @classmethod
    def from_array(cls, states, actions, rewards, next_states, absorbings, lasts, policy_state=None,
                   policy_next_state=None, extras=None, horizon=None, gamma=0.99, backend='numpy', policy_backend=None,
                   device=None, agent_device=None, continuing=False):
        """
        Creates a dataset of transitions from the provided arrays.

        Args:
            states (array): array of states;
            actions (array): array of actions;
            rewards (array): array of rewards;
            next_states (array): array of next_states;
            absorbings (array): array of absorbing flags;
            lasts (array): array of last flags;
            policy_state (array, None): array of policy internal states;
            policy_next_state (array, None): array of next policy internal states;
            extras (ExtraInfo, None): step info, episode info and policy parameters to copy into the dataset;
            horizon (int, None): horizon of the mdp;
            gamma (float, 0.99): discount factor;
            backend (str, 'numpy'): backend to be used by the dataset;
            policy_backend (str, None): backend to be used for the policy state arrays; defaults to ``backend``;
            device (str, None): device the environment arrays are stored on, or ``None`` for the default one;
            agent_device (str, None): device the policy state arrays are stored on, or ``None`` for the default one;
            continuing (bool, False): whether row 0 continues the episode left open at the end of the dataset this
                one is appended to. By default the dataset is standalone: consecutive rows are consecutive steps of
                one stream and row 0 continues nothing.

        Returns:
            The list of transitions.

        """
        layout = StreamLayout.from_rows(len(states), backend, device, continuing=continuing)
        return cls._from_components(states, actions, rewards, next_states, absorbings, lasts, layout,
                                    policy_state=policy_state, policy_next_state=policy_next_state, extras=extras,
                                    horizon=horizon, gamma=gamma, backend=backend, policy_backend=policy_backend,
                                    device=device, agent_device=agent_device)

    @property
    def last_or_boundary(self):
        """
        The flags marking the final row of every stored segment: every ``last`` plus every row whose successor is not
        stored right after it, and the final row.

        """
        raise NotImplementedError

    @property
    def info(self):
        """
        Returns:
            An :class:`InfoBatch` holding an array per key of the step information and the mask of the reported
            entries. It describes the dataset as of this call and does not update as further steps are collected.

        """
        return self._extras.parse_steps()

    @property
    def episode_info(self):
        """
        Returns:
            An :class:`InfoBatch` holding an array per key of the episode information and the mask of the
            reported entries. It describes the dataset as of this call and does not update as further episodes are
            collected.

        """
        return self._extras.parse_episodes()

    @property
    def theta(self):
        """
        Returns:
            The policy parameters of every episode, stacked along the first axis, with the environments one after
            the other; ``None`` when there are none.

        """
        return self._extras.theta

    @property
    def episodes_length(self):
        """
        Compute the length of each episode in the dataset.

        Returns:
            An array with the length of each episode in the dataset.

        """
        raise NotImplementedError

    @property
    def n_episodes(self):
        raise NotImplementedError

    @property
    def n_absorbing_episodes(self):
        raise NotImplementedError

    @property
    def n_steps(self):
        """
        Returns:
            The number of steps stored in the dataset, the positions holding no step excluded: equal to :attr:`size`
            for a single environment, at most :attr:`size` for parallel environments.

        """
        raise NotImplementedError

    @property
    def undiscounted_return(self):
        return self.compute_J()

    @property
    def discounted_return(self):
        return self.compute_J(self._dataset_info.gamma)

    @property
    def capacity(self):
        """
        The number of transitions the dataset can hold, or ``None`` when it grows without bound (list backend).

        """
        return self._data.capacity

    @property
    def history_state(self):
        """
        The history stream entries attached to the rows that start a segment continuing rows stored elsewhere.

        """
        return self._history_state

    def _agent_rows(self, rows):
        if isinstance(rows, (int, slice)):
            return rows
        return ArrayBackend.convert(rows, to=self._dataset_info.agent_backend_name,
                                    device=self._dataset_info.agent_device)

    def _episode_returns(self, ends, reward, last, gamma, skip_incomplete):
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device

        if len(last) == 0:
            return backend.zeros(0, device=device)

        ends_ep, r_ep, last_ep = split_episodes(ends, reward, last)

        if len(r_ep.shape) == 1:
            ends_ep, r_ep, last_ep = (backend.expand_dims(array, 0) for array in (ends_ep, r_ep, last_ep))
        if skip_incomplete:
            r_ep = r_ep[last_ep[ends_ep > 0] > 0]
        js = backend.zeros(r_ep.shape[0], dtype=r_ep.dtype, device=device)

        for k in range(r_ep.shape[1]):
            js += gamma ** k * r_ep[..., k]

        return js

    def _episodes_length(self, ends, last):
        backend = self._dataset_info.env_backend
        device = self._dataset_info.env_device

        if len(last) == 0:
            return backend.as_array(list(), device=device)

        end = backend.where(ends > 0)[0]
        start = backend.concatenate([backend.zeros(1, dtype=int, device=device), end[:-1] + 1])
        return (end - start + 1)[last[end] > 0]

    def _glued(self):
        if self._layout.n_joins == 0:
            return self, None
        order, layout, glued = self._layout.glue(self._last_array())
        dataset = self.create_raw_instance(self._dataset_info)
        dataset._extras = self._extras.reorder_steps(order)
        dataset._data = self._data.get_view(order, copy=True)
        dataset._agent_data = (self._agent_data.get_view(self._agent_rows(order), copy=True)
                               if self._agent_data is not None else None)
        dataset._layout = layout
        dataset._history_state = self._history_state.drop(glued, len(self)).get_view(order, len(self))
        return dataset, order

    def _segment_starts(self, last):
        return self._layout.segment_starts(last)

    def _view_rows(self, index, copy, layout):
        dataset = self.create_raw_instance(self._dataset_info)

        dataset._extras = self._extras.get_view(index, copy)
        dataset._data = self._data.get_view(index, copy)
        dataset._agent_data = (self._agent_data.get_view(self._agent_rows(index), copy)
                               if self._agent_data is not None else None)
        dataset._layout = layout
        dataset._history_state = self._history_state.get_view(index, len(self))

        return dataset

    def _clear_rows(self):
        self._extras.clear()
        super()._clear_rows()

    def _add_all_save_attr(self):
        super()._add_all_save_attr()
        self._add_save_attr(
            _extras='mushroom',
            _history_state='mushroom'
        )

    @classmethod
    def _from_components(cls, states, actions, rewards, next_states, absorbings, lasts, layout, policy_state=None,
                         policy_next_state=None, extras=None, horizon=None, gamma=0.99, backend='numpy',
                         policy_backend=None, device=None, agent_device=None, history_state=None):
        assert len(states) == len(actions) == len(rewards) == len(next_states) == len(absorbings) == len(lasts)

        if policy_state is not None:
            assert len(states) == len(policy_state) == len(policy_next_state)

        if policy_backend is None:
            policy_backend = backend

        dataset = cls.create_raw_instance()

        if extras is None:
            dataset._extras = ExtraInfo(1, backend, device, theta_backend=policy_backend, theta_device=agent_device)
        else:
            dataset._extras = extras.copy()

        env_arrays = [states, actions, rewards, next_states, absorbings, lasts]
        dataset._data = Container.from_array(env_arrays, device=device, backend=backend)

        if policy_state is not None:
            agent_arrays = [policy_state, policy_next_state]
            dataset._agent_data = Container.from_array(agent_arrays, device=agent_device, backend=policy_backend)
        else:
            dataset._agent_data = None

        dataset._layout = layout
        dataset._history_state = HistoryState(policy_backend, agent_device) if history_state is None else history_state

        state_shape = cls._infer_shape(states)
        action_shape = cls._infer_shape(actions)
        state_dtype = cls._infer_dtype(states)
        action_dtype = cls._infer_dtype(actions)
        policy_state_shape = None if policy_state is None else cls._infer_shape(policy_state)

        dataset._dataset_info = DataBufferInfo(backend, policy_backend, device, agent_device, horizon, gamma,
                                               state_shape, state_dtype, action_shape, action_dtype, policy_state_shape)

        return dataset

    @staticmethod
    def _create_info(mdp_info, agent_info):
        env_backend_name = mdp_info.backend_name
        if not np.isfinite(mdp_info.horizon):
            assert env_backend_name != 'torch', "Infinite-horizon collection is not supported for the torch backend."
            assert agent_info.policy_state_shape is None or agent_info.backend_name != 'torch', \
                "Infinite-horizon collection is not supported for a stateful torch agent."
            env_backend_name = 'list'

        return DataBufferInfo(env_backend_name, agent_info.backend_name, mdp_info.device, agent_info.device,
                              mdp_info.horizon, mdp_info.gamma, mdp_info.observation_space.shape,
                              mdp_info.observation_space.data_type, mdp_info.action_space.shape,
                              mdp_info.action_space.data_type, agent_info.policy_state_shape, n_envs=mdp_info.n_envs)

    @staticmethod
    def _infer_shape(data):
        if hasattr(data, 'shape'):
            return data.shape[1:]
        return data[0].shape if len(data) and hasattr(data[0], 'shape') else ()

    @staticmethod
    def _infer_dtype(data):
        if hasattr(data, 'dtype'):
            return data.dtype
        return data[0].dtype if len(data) and hasattr(data[0], 'dtype') else None


from .stream_dataset import StreamDataset  # noqa: E402
from .vectorized_dataset import VectorizedDataset  # noqa: E402
