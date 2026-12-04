import warnings

from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject


class MDPInfo(MushroomBackendObject):
    """
    This class is used to store the information of the environment.

    """
    def __init__(self, observation_space, action_space, gamma, horizon, dt=1e-1, backend='numpy', device=None,
                 n_envs=1):
        """
        Constructor.

        Args:
             observation_space ([Box, Discrete]): the state space;
             action_space ([Box, Discrete]): the action space;
             gamma (float): the discount factor;
             horizon (int): the horizon;
             dt (float, 1e-1): the control timestep of the environment;
             backend (str, 'numpy'): the type of data library used to generate state and actions;
             device (str, None): device the environment data is stored on, only allowed with the torch backend;
             n_envs (int, 1): number of parallel copies of the environment.

        Raises:
            ValueError: if ``device`` is not ``None`` and the backend does not support devices.

        """
        super().__init__(backend, device)

        self.observation_space = observation_space
        self.action_space = action_space
        self.gamma = gamma
        self.horizon = horizon
        self.dt = dt
        self.n_envs = n_envs

        self._add_save_attr(
            observation_space='mushroom',
            action_space='mushroom',
            gamma='primitive',
            horizon='primitive',
            dt='primitive',
            n_envs='primitive'
        )

    @property
    def size(self):
        """
        Returns:
            The sum of the number of discrete states and discrete actions. Only works for discrete spaces.

        """
        return self.observation_space.size + self.action_space.size

    @property
    def shape(self):
        """
        Returns:
            The concatenation of the shape tuple of the state and action spaces.

        """
        return self.observation_space.shape + self.action_space.shape


class Environment(object):
    """
    Basic interface used by any MushroomRL environment.

    """

    @classmethod
    def register(cls):
        """
        Register an environment in the environment list.

        """
        env_name = cls.name()

        if env_name not in Environment._registered_envs:
            Environment._registered_envs[env_name] = cls

    @classmethod
    def name(cls):
        """
        Returns:
            The name of the class.

        """
        return cls.__name__

    def full_name(self):
        """
        Return a name identifying the specific environment, and not only its class. Environments wrapping a
        suite of tasks override this method to append the task they were built with, using the same '.'
        separator accepted by the ``make`` method, so that the returned string rebuilds the environment.

        Returns:
            The name of the environment.

        """
        return self.name()

    @staticmethod
    def list_registered():
        """
        List registered environments.

        Returns:
             The list of the registered environments.

        """
        return list(Environment._registered_envs.keys())

    @staticmethod
    def make(env_name, *args, **kwargs):
        """
        Generate an environment given an environment name and parameters.
        The environment is created using the generate method, if available. Otherwise, the constructor is used.
        The generate method has a simpler interface than the constructor, making it easier to generate a standard
        version of the environment. If the environment name contains a '.' separator, the string is split, the first
        element is used to select the environment and the other elements are passed as positional parameters.

        Args:
            env_name (str): Name of the environment,
            *args: positional arguments to be provided to the environment generator;
            **kwargs: keyword arguments to be provided to the environment generator.

        Returns:
            An instance of the constructed environment.

        """

        if '.' in env_name:
            env_data = env_name.split('.')
            env_name = env_data[0]
            args = env_data[1:] + list(args)

        env = Environment._registered_envs[env_name]

        if hasattr(env, 'generate'):
            return env.generate(*args, **kwargs)
        else:
            return env(*args, **kwargs)

    def __init__(self, mdp_info):
        """
        Constructor.

        Args:
             mdp_info (MDPInfo): an object containing the info of the environment.

        """
        self._mdp_info = mdp_info

    def seed(self, seed):
        """
        Set the seed of the environment.

        Args:
            seed (int, None): the value of the seed. If None, the random number generator of the environment
                is left untouched.

        """
        warnings.warn('This environment has no custom seed. The call will have no effect. '
                      'You can set the seed manually by setting numpy/torch seed')

    def reset(self, state=None):
        """
        Reset the environment to the initial state.

        Args:
            state (Array, None): the state to set to the current state.

        Returns:
            The initial state and a dictionary containing the info for the episode.

        """
        raise NotImplementedError

    def step(self, action):
        """
        Move the agent from its current state according to the action.

        Args:
            action (Array): the action to execute.

        Returns:
            The state reached by the agent executing ``action`` in its current  state, the reward obtained in the
            transition and a flag to signal if the next state is absorbing. Also, an additional dictionary is
            returned (possibly empty).

        """
        raise NotImplementedError

    def render(self, record=False):
        """
        Render the environment to screen.

        Args:
            record (bool, False): whether the visualized image should be returned or not.

        Returns:
            The visualized image, or None if the record flag is set to false.

        """
        raise NotImplementedError

    def stop(self):
        """
        Method used to stop an env. Useful when dealing with real world environments, simulators, or when using
        openai-gym rendering

        """
        pass

    @property
    def info(self):
        """
        Returns:
             An object containing the info of the environment.

        """
        return self._mdp_info

    def _bound(self, x, min_value, max_value):
        """
        Method used to bound state and action variables.

        Args:
            x: the variable to bound;
            min_value: the minimum value;
            max_value: the maximum value;

        Returns:
            The bounded variable.

        """
        backend = self.info.backend
        return backend.maximum(min_value, backend.minimum(x, max_value))

    _registered_envs = dict()


def register_env(cls):
    """
    Class decorator registering an environment in the environment list. A registered environment can be
    built by name with ``Environment.make``. Registering a name that is already in the list has no effect.

    Args:
        cls (type): the environment class to register.

    Returns:
        The class, unchanged.

    """
    cls.register()

    return cls
