import numpy as np

from dm_control import suite
from dm_control.suite.wrappers import pixels


from mushroom_rl.core import Environment, EnvInfo, register_env
from mushroom_rl.core.spaces import Box
from mushroom_rl.utils.viewer import ImageViewer


@register_env
class DMControl(Environment):
    """
    Interface for dm_control suite Mujoco environments. It makes it possible to
    use every dm_control suite Mujoco environment just providing the necessary
    information.

    """
    def __init__(self, domain_name, task_name, horizon=None, gamma=0.99, task_kwargs=None, dt=.01, width_screen=480,
                 height_screen=480, camera_id=0, use_pixels=False, pixels_width=64, pixels_height=64, action_repeat=1):
        """
        Constructor.

        Args:
             domain_name (str): name of the environment;
             task_name (str): name of the task of the environment;
             horizon (int, None): the horizon;
             gamma (float, 0.99): the discount factor;
             task_kwargs (dict, None): parameters of the task;
             dt (float, .01): duration of a control step;
             width_screen (int, 480): width of the screen;
             height_screen (int, 480): height of the screen;
             camera_id (int, 0): position of camera to render the environment;
             use_pixels (bool, False): if True, pixel observations are used
                rather than the state vector;
             pixels_width (int, 64): width of the pixel observation;
             pixels_height (int, 64): height of the pixel observation;
             action_repeat (int, 1): number of consecutive dm_control steps each action is applied for. The
                rewards of the repeated steps are summed without discounting, and the observation of the last
                one is returned. The horizon counts repeated steps as one.

        """
        assert action_repeat >= 1, 'action_repeat must be at least 1.'

        # Environment creation
        self._domain_name = domain_name
        self._task_name = task_name
        self._action_repeat = action_repeat

        self.env = suite.load(domain_name, task_name, task_kwargs=task_kwargs)
        if use_pixels:
            self.env = pixels.Wrapper(self.env, render_kwargs={'width': pixels_width, 'height': pixels_height})

        # get the default horizon
        if horizon is None:
            horizon = self.env._step_limit

        # Hack to ignore dm_control time limit.
        self.env._step_limit = np.inf

        if use_pixels:
            self._convert_observation_space = self._convert_observation_space_pixels
            self._convert_observation = self._convert_observation_pixels
        else:
            self._convert_observation_space = self._convert_observation_space_vector
            self._convert_observation = self._convert_observation_vector

        # Environment properties
        action_space = self._convert_action_space(self.env.action_spec())
        observation_space = self._convert_observation_space(self.env.observation_spec())
        env_info = EnvInfo(observation_space, action_space, gamma, horizon, dt)

        self._height_screen = height_screen
        self._width_screen = width_screen
        self._viewer = ImageViewer((self._width_screen, self._height_screen), dt, software_framebuffer=True)
        self._camera_id = camera_id

        super().__init__(env_info)

        self._state = None

    def full_name(self):
        return f'{self.name()}.{self._domain_name}.{self._task_name}'

    def seed(self, seed):
        if seed is not None:
            self.env.task.random.seed(seed)

    def reset(self, state=None):
        if state is None:
            self._state = self._convert_observation(self.env.reset().observation)
        else:
            raise NotImplementedError

        return self._state.copy(), {}

    def step(self, action):
        reward = 0.

        for _ in range(self._action_repeat):
            step = self.env.step(action)
            reward += step.reward
            absorbing = step.last()

            if absorbing:
                break

        self._state = self._convert_observation(step.observation)

        return self._state.copy(), reward, absorbing, {}

    def render(self, record=False):
        img = self.env.physics.render(self._height_screen,
                                      self._width_screen,
                                      self._camera_id)

        self._viewer.display(img)

        if record:
            return img
        else:
            return None

    def stop(self):
        self._viewer.close()

    @staticmethod
    def _convert_observation_space_vector(observation_space):
        observation_shape = 0
        for i in observation_space:
            shape = observation_space[i].shape
            observation_var = 1
            for dim in shape:
                observation_var *= dim
            observation_shape += observation_var

        return Box(low=-np.inf, high=np.inf, shape=(observation_shape,))

    @staticmethod
    def _convert_observation_space_pixels(observation_space):
        img_size = observation_space['pixels'].shape

        return Box(low=0., high=255., shape=(3, img_size[0], img_size[1]), data_type=np.uint8)

    @staticmethod
    def _convert_action_space(action_space):
        low = action_space.minimum
        high = action_space.maximum

        return Box(low=np.array(low), high=np.array(high))

    @staticmethod
    def _convert_observation_vector(observation):
        obs = list()
        for i in observation:
            obs.append(np.atleast_1d(observation[i]).flatten())

        return np.concatenate(obs)

    @staticmethod
    def _convert_observation_pixels(observation):
        return observation['pixels'].transpose((2, 0, 1))
