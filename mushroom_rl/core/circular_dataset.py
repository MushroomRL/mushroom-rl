from mushroom_rl.core.dataset import Dataset
from mushroom_rl.core.dataset_info import DatasetInfo


class CircularDataset(Dataset):
    """
    Class for a dataset stored in a circular buffer of fixed capacity, whose new rows overwrite the oldest ones once
    it is full. No extra info is stored.

    This is a facade that, depending on the dataset information, dispatches to a single-environment
    (:class:`SequentialCircularDataset`), whose rows are indexed by buffer position, or to a vectorized
    (:class:`VectorizedCircularDataset`) implementation, whose rows hold one step per environment and whose steps are
    indexed by cell, ``row * n_envs + env``.

    """
    def __new__(cls, dataset_info=None, max_size=None):
        if cls is not CircularDataset:
            return super().__new__(cls)
        if dataset_info is not None and dataset_info.n_envs > 1:
            return super().__new__(VectorizedCircularDataset)
        return super().__new__(SequentialCircularDataset)

    def __init__(self, dataset_info, max_size):
        """
        Constructor.

        Args:
            dataset_info (DatasetInfo): the static information used to build the dataset;
            max_size (int): the capacity of the buffer.

        """
        super().__init__(dataset_info, n_steps=max_size)

    def __add__(self, other):
        result = self.copy()
        result += other

        return result

    def __iadd__(self, other):
        self.append_batch(other._time_ordered())

        return self

    def append_replay_batch(self, dataset):
        """
        Write a dataset at the write head, moving it forward.

        Args:
            dataset (Dataset): the dataset to write.

        Returns:
            The buffer position of every step of ``dataset``, whether each of them was written, or ``None`` when every
            one was, and the first buffer position written.

        """
        raise NotImplementedError

    def append_batch(self, other):
        """
        Write a dataset at the write head, as :meth:`append_replay_batch`.

        Args:
            other (Dataset): the dataset to write.

        """
        self.append_replay_batch(other)

    def append_episode_info(self, info, mask=None):
        """
        Raises:
            TypeError: always, a circular dataset does not store episode information.

        """
        raise TypeError("A circular dataset does not store episode information.")

    def append_theta(self, theta):
        """
        Raises:
            TypeError: always, a circular dataset does not store policy parameters.

        """
        raise TypeError("A circular dataset does not store policy parameters.")

    def reserve(self, capacity):
        """
        Raises:
            NotImplementedError: always, the capacity of the buffer is fixed at construction.

        """
        raise NotImplementedError("The capacity of a circular dataset is fixed at construction.")

    def parse(self, to=None, device=None, get_policy_state=False):
        """
        Return the stored episodes as a batch of arrays, each episode from its oldest stored step on and the
        episodes oldest first. The returned ``last`` flags mark the final row of every stored segment.

        Args:
            to (str, None): the backend to be used for the returned arrays. By default, the dataset backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one;
            get_policy_state (bool, False): whether the batch also holds the policy state and policy next state
                arrays.

        Returns:
            The :class:`~mushroom_rl.core.batch.Batch` holding the state, action, reward, next state, absorbing and
            last arrays and, when requested, the policy states.

        Raises:
            AssertionError: if the policy state is requested from a dataset that does not store it.

        """
        return self._time_ordered().parse(to, device, get_policy_state)

    def parse_policy_state(self, to=None, device=None):
        """
        Return the policy state arrays of the stored episodes, in the order of :meth:`parse`.

        Args:
            to (str, None): the backend to be used for the returned arrays. By default, the policy's backend is used;
            device (str, None): device the returned arrays are placed on, or ``None`` for the default one.

        Returns:
            A tuple containing the policy state and policy next state arrays.

        """
        return self._time_ordered().parse_policy_state(to, device)

    def history_cut(self, anchors, n_hops):
        """
        Check which anchors have a history window reaching a step that is no longer stored.

        Args:
            anchors (Array): the buffer position of each walk;
            n_hops (int): the number of steps to walk back.

        Returns:
            Whether walking back ``n_hops`` steps of the episode of each anchor reaches a step that is no longer stored.

        """
        return self._layout.history_cut(self._last_array(), anchors, n_hops)

    def select_first_episodes(self, n_episodes):
        """
        Return the oldest ``n_episodes`` stored episodes.

        Args:
            n_episodes (int): the number of episodes to pick from the dataset.

        Returns:
            A dataset containing the oldest ``n_episodes`` stored episodes, each in time order.

        Raises:
            IndexError: if the dataset holds fewer than ``n_episodes`` complete episodes.

        """
        return self._time_ordered().select_first_episodes(n_episodes)

    def get_init_states(self):
        """
        Get the initial states of the stored episodes.

        Returns:
            An array of the initial states of the stored episodes, oldest first.

        """
        return self._time_ordered().get_init_states()

    def compute_J(self, gamma=1., skip_incomplete=True):
        """
        Compute the cumulative discounted reward of each stored episode.

        Args:
            gamma (float, 1.): discount factor;
            skip_incomplete (bool, True): whether to leave out the episodes whose last step is not stored yet.

        Returns:
            The cumulative discounted reward of each stored episode, oldest first.

        """
        return self._time_ordered().compute_J(gamma, skip_incomplete)

    def sample(self, n_samples, device=None, n_hops=0):
        """
        Draw stored steps uniformly. Once the buffer has wrapped, the steps whose ``n_hops`` previous buffer positions
        of the same environment reach past the oldest stored step are not drawn.

        Args:
            n_samples (int): the number of steps to draw;
            device (str, None): the device of the drawn positions;
            n_hops (int, 0): the number of previous buffer positions each drawn step needs.

        Returns:
            The drawn buffer positions, or ``None`` when the positions to draw among must be selected with
            :meth:`stored` first.

        """
        raise NotImplementedError

    def stored(self, positions):
        """
        Args:
            positions (Array): buffer positions.

        Returns:
            Whether each position holds a step.

        """
        raise NotImplementedError

    @classmethod
    def generate(cls, mdp_info, agent_info, max_size):
        """
        Build an empty circular dataset for the given MDP and agent.

        Args:
            mdp_info (MDPInfo): information about the MDP;
            agent_info (AgentInfo): information about the agent;
            max_size (int): the capacity of the buffer.

        Returns:
            The empty circular dataset.

        """
        return cls(DatasetInfo.create_dataset_info(mdp_info, agent_info), max_size)

    @classmethod
    def from_array(cls, states, actions, rewards, next_states, absorbings, lasts, policy_state=None,
                   policy_next_state=None, extras=None, horizon=None, gamma=0.99, backend='numpy', policy_backend=None,
                   device=None, agent_device=None, continuing=False, max_size=None):
        """
        Creates a circular dataset of transitions from the provided arrays, written in order from the start of the
        buffer.

        Args:
            states (array): array of states;
            actions (array): array of actions;
            rewards (array): array of rewards;
            next_states (array): array of next_states;
            absorbings (array): array of absorbing flags;
            lasts (array): array of last flags;
            policy_state (array, None): array of policy internal states;
            policy_next_state (array, None): array of next policy internal states;
            extras (ExtraInfo, None): step info, episode info and policy parameters, dropped;
            horizon (int, None): horizon of the mdp;
            gamma (float, 0.99): discount factor;
            backend (str, 'numpy'): backend to be used by the dataset;
            policy_backend (str, None): backend to be used for the policy state arrays; defaults to ``backend``;
            device (str, None): device the environment arrays are stored on, or ``None`` for the default one;
            agent_device (str, None): device the policy state arrays are stored on, or ``None`` for the default one;
            continuing (bool, False): whether row 0 continues an episode whose earlier steps are not stored;
            max_size (int, None): the capacity of the buffer; by default the number of transitions.

        Returns:
            The circular dataset.

        Raises:
            ValueError: if there are more transitions than ``max_size``.

        """
        dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                     policy_state=policy_state, policy_next_state=policy_next_state,
                                     horizon=horizon, gamma=gamma, backend=backend, policy_backend=policy_backend,
                                     device=device, agent_device=agent_device, continuing=continuing)
        circular = cls(dataset._dataset_info, len(dataset) if max_size is None else max_size)
        circular.append_replay_batch(dataset)

        return circular

    @property
    def episodes_length(self):
        """
        Compute the length of each stored episode.

        Returns:
            An array with the length of each stored episode, oldest first.

        """
        return self._time_ordered().episodes_length

    @property
    def is_circular(self):
        return True

    @property
    def max_size(self):
        """
        Returns:
            The capacity of the buffer.

        """
        return self._layout.max_size

    @property
    def write_head(self):
        """
        Returns:
            The buffer position the next row is written at.

        """
        return self._layout.write_head

    @property
    def full(self):
        """
        Returns:
            Whether the buffer has wrapped around.

        """
        return self._layout.full

    @property
    def size(self):
        """
        Returns:
            The number of buffer positions stored.

        """
        return self._layout.size

    @property
    def stride(self):
        """
        Returns:
            The distance between the buffer positions of two consecutive steps of an episode.

        """
        raise NotImplementedError

    def _time_ordered(self):
        raise NotImplementedError

    def _walk_last(self):
        return self._last_array()

    @classmethod
    def _view_class(cls):
        return Dataset


from ._impl.circular import SequentialCircularDataset, VectorizedCircularDataset  # noqa: E402
