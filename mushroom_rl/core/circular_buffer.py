from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.databuffer import DataBuffer
from mushroom_rl.core.dataset import Dataset
from mushroom_rl.core.databuffer_info import DataBufferInfo


class CircularBuffer(DataBuffer):
    """
    Class for transitions stored in a circular buffer of fixed capacity, whose new rows overwrite the oldest ones once
    it is full. No extra info is stored.

    This is a facade that, depending on the dataset information, dispatches to a single-environment
    (:class:`SequentialCircularBuffer`), whose rows are indexed by buffer position, or to a vectorized
    (:class:`VectorizedCircularBuffer`) implementation, whose rows hold one step per environment and whose steps are
    indexed by cell, ``row * n_envs + env``.

    """
    def __new__(cls, dataset_info=None, max_size=None):
        if cls is not CircularBuffer:
            return super().__new__(cls)
        if dataset_info is not None and dataset_info.n_envs > 1:
            return super().__new__(VectorizedCircularBuffer)
        return super().__new__(SequentialCircularBuffer)

    def __init__(self, dataset_info, max_size):
        """
        Constructor.

        Args:
            dataset_info (DataBufferInfo): the static information used to build the circular buffer;
            max_size (int): the capacity of the circular buffer.

        Raises:
            NotImplementedError: if ``dataset_info`` uses the list backend.

        """
        if 'list' in (dataset_info.env_backend_name, dataset_info.agent_backend_name):
            raise NotImplementedError("The list backend is not currently supported by circular buffers.")
        super().__init__(dataset_info, n_steps=max_size)
        self._add_all_save_attr()

    def __len__(self):
        return len(self._layout)

    def append(self, dataset):
        """
        Write a dataset at the write head, moving it forward.

        Args:
            dataset (Dataset): the dataset to write.

        Returns:
            The buffer position of every step of ``dataset``, whether each of them was written, or ``None`` when every
            one was, and the first buffer position written.

        """
        raise NotImplementedError

    def clear(self):
        """
        Drop every stored row, moving the write head back to the start of the circular buffer.

        """
        raise NotImplementedError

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

    def sample(self, n_samples, device=None, n_hops=0):
        """
        Draw stored steps uniformly. Once the circular buffer has wrapped, the steps whose ``n_hops`` previous buffer
        positions of the same environment reach past the oldest stored step are not drawn.

        Args:
            n_samples (int): the number of steps to draw;
            device (str, None): the device of the drawn positions;
            n_hops (int, 0): the number of previous buffer positions each drawn step needs.

        Returns:
            The drawn buffer positions, or ``None`` when the positions to draw among must be selected with
            :meth:`is_valid_position` first.

        """
        raise NotImplementedError

    def is_valid_position(self, positions):
        """
        Args:
            positions (Array): buffer positions.

        Returns:
            Whether each position holds a step.

        """
        raise NotImplementedError

    @classmethod
    def generate(cls, env_info, agent_info, max_size, store_policy_state=True):
        """
        Build an empty circular buffer for the given environment and agent, storing every array in the backend and on
        the device of the agent.

        Args:
            env_info (EnvInfo): information about the environment;
            agent_info (AgentInfo): information about the agent;
            max_size (int): the capacity of the circular buffer;
            store_policy_state (bool, True): whether the policy state of a stateful agent is stored.

        Returns:
            The empty circular buffer.

        """
        backend_name = agent_info.backend_name
        backend = ArrayBackend.get_array_backend(backend_name)
        device = agent_info.device
        policy_state_shape = agent_info.policy_state_shape if store_policy_state else None
        dataset_info = DataBufferInfo(backend_name, backend_name, device, device, env_info.horizon, env_info.gamma,
                                      env_info.observation_space.shape,
                                      backend.to_backend_dtype(env_info.observation_space.data_type),
                                      env_info.action_space.shape,
                                      backend.to_backend_dtype(env_info.action_space.data_type), policy_state_shape,
                                      n_envs=env_info.n_envs)

        return cls(dataset_info, max_size)

    @classmethod
    def from_array(cls, states, actions, rewards, next_states, absorbings, lasts, policy_state=None,
                   policy_next_state=None, extras=None, horizon=None, gamma=0.99, backend='numpy', policy_backend=None,
                   device=None, agent_device=None, continuing=False, max_size=None):
        """
        Creates a circular buffer of transitions from the provided arrays, written in order from the start of the
        circular buffer.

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
            horizon (int, None): horizon of the environment;
            gamma (float, 0.99): discount factor;
            backend (str, 'numpy'): backend to be used by the circular buffer;
            policy_backend (str, None): backend to be used for the policy state arrays; defaults to ``backend``;
            device (str, None): device the environment arrays are stored on, or ``None`` for the default one;
            agent_device (str, None): device the policy state arrays are stored on, or ``None`` for the default one;
            continuing (bool, False): unused;
            max_size (int, None): the capacity of the circular buffer; by default the number of transitions.

        Returns:
            The circular buffer.

        Raises:
            ValueError: if there are more transitions than ``max_size``.

        """
        dataset = Dataset.from_array(states, actions, rewards, next_states, absorbings, lasts,
                                     policy_state=policy_state, policy_next_state=policy_next_state,
                                     horizon=horizon, gamma=gamma, backend=backend, policy_backend=policy_backend,
                                     device=device, agent_device=agent_device)
        circular = cls(dataset._dataset_info, len(dataset) if max_size is None else max_size)
        circular.append(dataset)

        return circular

    @property
    def is_circular(self):
        return True

    @property
    def max_size(self):
        """
        Returns:
            The capacity of the circular buffer, in buffer positions: :attr:`size` reaches it once the circular buffer
            is full.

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
            Whether the circular buffer has wrapped around.

        """
        return self._layout.full

    @property
    def stride(self):
        """
        Returns:
            The distance between the buffer positions of two consecutive steps of an episode.

        """
        return self._layout.n_envs

    def _walk_last(self):
        return self._last_array()


from ._impl.circular import SequentialCircularBuffer, VectorizedCircularBuffer  # noqa: E402
