from mushroom_rl.core.mushroom_object import MushroomObject
from mushroom_rl.core.array_backend import ArrayBackend


class DataBufferInfo(MushroomObject):
    """
    Static information needed to build a :class:`DataBuffer`. A data buffer keeps its data in two backend-aware
    groups: the environment data (state, action, reward, next state, absorbing and last flags) and the agent data
    (the policy state). This class stores the array backend and device of each group, together with the shapes and
    dtypes of the states and actions, the horizon, the discount factor and the number of parallel environments.

    """
    def __init__(self, env_backend, agent_backend, env_device, agent_device, horizon, gamma, state_shape, state_dtype,
                 action_shape, action_dtype, policy_state_shape, n_envs=1):
        """
        Constructor.

        Args:
            env_backend (str): array backend of the environment data (``'numpy'``, ``'torch'`` or ``'list'``);
            agent_backend (str): array backend of the agent (policy state) data;
            env_device (str, None): device of the environment data, only allowed with the torch backend;
            agent_device (str, None): device of the agent data, only allowed with the torch backend;
            horizon (int): horizon of the MDP;
            gamma (float): discount factor;
            state_shape (tuple): shape of a single state;
            state_dtype: data type of the states;
            action_shape (tuple): shape of a single action;
            action_dtype: data type of the actions;
            policy_state_shape (tuple, None): shape of the policy state, or ``None`` if the agent is stateless;
            n_envs (int, 1): number of parallel environments.

        Raises:
            ValueError: if a device is given for a backend that does not support devices.

        """
        self.env_backend_name = env_backend
        self.agent_backend_name = agent_backend
        self.env_device = self.env_backend.check_device(env_device)
        self.agent_device = self.agent_backend.check_device(agent_device)
        self.horizon = horizon
        self.gamma = gamma
        self.state_shape = state_shape
        self.state_dtype = state_dtype
        self.action_shape = action_shape
        self.action_dtype = action_dtype
        self.policy_state_shape = policy_state_shape
        self.n_envs = n_envs

        self._add_save_attr(
            env_backend_name='primitive',
            agent_backend_name='primitive',
            env_device='none',
            agent_device='none',
            gamma='primitive',
            horizon='primitive',
            state_shape='primitive',
            state_dtype='primitive',
            action_shape='primitive',
            action_dtype='primitive',
            policy_state_shape='primitive',
            n_envs='primitive'
        )

    def flat(self):
        """
        Returns:
            A copy of this data buffer info describing a single, non-vectorized environment.

        """
        return DataBufferInfo(self.env_backend_name, self.agent_backend_name, self.env_device, self.agent_device,
                              self.horizon, self.gamma, self.state_shape, self.state_dtype, self.action_shape,
                              self.action_dtype, self.policy_state_shape)

    @property
    def env_backend(self):
        """
        The :class:`ArrayBackend` of the environment data.

        """
        return ArrayBackend.get_array_backend(self.env_backend_name)

    @property
    def agent_backend(self):
        """
        The :class:`ArrayBackend` of the agent (policy state) data.

        """
        return ArrayBackend.get_array_backend(self.agent_backend_name)

    def _post_load(self, device):
        self.env_device = self.env_backend.resolve_device(device)
        self.agent_device = self.agent_backend.resolve_device(device)
