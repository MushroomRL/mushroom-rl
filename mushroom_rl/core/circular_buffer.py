from mushroom_rl.core.dataset import Dataset
from mushroom_rl.core.databuffer_info import DatasetInfo
from mushroom_rl.core.stream_dataset import StreamDataset


class CircularDataset(StreamDataset):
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

    def __len__(self):
        return len(self._layout)

    def __add__(self, other):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be joined.")

    def __iadd__(self, other):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be joined.")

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

    def append_episode_info(self, info, mask=None, n_reset=None):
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

    def get_view(self, index, copy=False):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be viewed.")

    def flatten(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be flattened.")

    def parse(self, to=None, device=None, get_policy_state=False):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be parsed.")

    def parse_policy_state(self, to=None, device=None):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset cannot be parsed.")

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
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not select episodes.")

    def get_init_states(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not select episodes.")

    def compute_J(self, gamma=1., skip_incomplete=True):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not compute episode returns.")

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
            continuing (bool, False): unused;
            max_size (int, None): the capacity of the buffer; by default the number of transitions.

        Returns:
            The circular dataset.

        Raises:
            ValueError: if there are more transitions than ``max_size``.

        """
        dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                     policy_state=policy_state, policy_next_state=policy_next_state,
                                     horizon=horizon, gamma=gamma, backend=backend, policy_backend=policy_backend,
                                     device=device, agent_device=agent_device)
        circular = cls(dataset._dataset_info, len(dataset) if max_size is None else max_size)
        circular.append_replay_batch(dataset)

        return circular

    @property
    def episodes_length(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not compute episode lengths.")

    @property
    def last_or_boundary(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not mark its segments.")

    @property
    def n_episodes(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not count its episodes.")

    @property
    def n_absorbing_episodes(self):
        """
        Raises:
            NotImplementedError: always.

        """
        raise NotImplementedError("A circular dataset does not count its episodes.")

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
    def n_steps(self):
        """
        Returns:
            The number of buffer positions stored.

        """
        return self.size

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
        return self._layout.n_envs

    def _walk_last(self):
        return self._last_array()


from ._impl.circular import SequentialCircularDataset, VectorizedCircularDataset  # noqa: E402
