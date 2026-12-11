from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.core.mushroom_backend_object import MushroomBackendObject

from ._impl.extra_info import StepInfo, EpisodeInfo


class ExtraInfo(MushroomBackendObject):
    """
    Container for everything a dataset stores beside the transitions: the step information, the episode
    information and the per-episode policy parameters.

    """
    def __init__(self, n_envs, backend, device=None, vectorized=None, theta_backend=None, theta_device=None):
        """
        Constructor.

        Args:
            n_envs (int): number of parallel environments the information is reported for;
            backend (str): name of the array backend the parsed arrays are built in;
            device (str, None): device the parsed arrays are placed on;
            vectorized (bool, None): whether the information is provided in vectorized form. If None, it
                defaults to ``n_envs > 1``;
            theta_backend (str, None): name of the array backend of the policy parameters;
            theta_device (str, None): device the policy parameters are placed on.

        """
        super().__init__(backend, device)

        self._n_envs = n_envs
        self._vectorized = n_envs > 1 if vectorized is None else vectorized
        self._theta_backend_name = theta_backend if theta_backend is not None else backend
        self._theta_device = ArrayBackend.get_array_backend(self._theta_backend_name).check_device(theta_device)

        self._step_info = StepInfo(n_envs, backend, device, vectorized=self._vectorized)
        self._episode_info = EpisodeInfo(n_envs, backend, device, vectorized=self._vectorized)
        self._theta = EpisodeInfo(n_envs, self._theta_backend_name, self._theta_device, vectorized=self._vectorized)

        self._add_save_attr(
            _n_envs='primitive',
            _vectorized='primitive',
            _theta_backend_name='primitive',
            _theta_device='none',
            _step_info='mushroom',
            _episode_info='mushroom',
            _theta='mushroom'
        )

    def __add__(self, other):
        """
        Combine two ExtraInfo objects into a new one.

        Args:
            other (ExtraInfo): ExtraInfo which will be combined with this one.

        Returns:
            A new ExtraInfo holding the content of both.

        """
        extras = self.copy()
        extras += other

        return extras

    def __iadd__(self, other):
        """
        In-place append: extend every container with the content of another ExtraInfo.

        Args:
            other (ExtraInfo): ExtraInfo whose content will be appended.

        """
        n_steps = self._step_info.n_steps
        self._step_info += other._step_info
        self._episode_info.extend(other._episode_info, n_steps)
        self._theta.extend(other._theta, n_steps)

        return self

    def append_step(self, info):
        """
        Append the step information of one step.

        Args:
            info (dict): the information the step reported.

        """
        self._step_info.append(info)

    def append_episode(self, info, mask=None, n_reset=None):
        """
        Append the information reported by a reset, keeping only the environments that were reset. With a mask, the
        episodes start at the next step appended.

        Args:
            info (dict): the information the reset reported;
            mask (Array, None): boolean mask selecting the environments that were reset;
            n_reset (int, None): number of environments reset in ``mask``, counted from ``mask`` when ``None``.

        """
        self._episode_info.append(info, mask, n_reset, None if mask is None else self._step_info.n_steps)

    def append_theta(self, theta):
        """
        Append the policy parameters of the episode that is starting on the only environment.

        Args:
            theta (Array): the policy parameters.

        """
        self._theta.append({'theta': theta})

    def append_theta_vectorized(self, theta, mask, n_reset=None):
        """
        Append the policy parameters of the environments the mask selects, whose episodes start at the next step
        appended.

        Args:
            theta (Array): the policy parameters, one entry per environment;
            mask (Array): boolean mask selecting the environments that were reset;
            n_reset (int, None): number of environments reset in ``mask``, counted from ``mask`` when ``None``.

        """
        self._theta.append({'theta': theta}, mask, n_reset, self._step_info.n_steps)

    def parse_steps(self):
        """
        Returns:
            An InfoBatch holding an array per key of the step information and the mask of the reported entries.

        """
        return self._step_info.parse()

    def parse_episodes(self):
        """
        Returns:
            An InfoBatch holding an array per key of the episode information and the mask of the reported
            entries.

        """
        return self._episode_info.parse()

    def to_backend(self, backend, device=None):
        """
        Copy the information, to be parsed in another backend.

        Args:
            backend (str): name of the array backend the parsed arrays are built in;
            device (str, None): device the parsed arrays are placed on, or ``None`` for the default one.

        Returns:
            A new ExtraInfo holding the same content, parsed in the given backend.

        """
        extras = ExtraInfo(self._n_envs, backend, device, vectorized=self._vectorized,
                           theta_backend=backend, theta_device=device)
        extras._step_info = self._step_info.to_backend(backend, device)
        extras._episode_info = self._episode_info.to_backend(backend, device)
        extras._theta = self._theta.to_backend(backend, device)

        return extras

    def get_view(self, index, copy=False):
        """
        Select a subset of the stored steps.

        Args:
            index (int, slice, ndarray, tensor): the steps the result should contain;
            copy (bool, False): whether the steps should be copied rather than shared.

        Returns:
            A new ExtraInfo holding only the selected steps.

        """
        extras = self.empty()
        extras._step_info = self._step_info.get_view(index, copy)

        return extras

    def split(self, n_steps, step, consumed=None):
        """
        Split off the leading steps along with the episodes starting in them; this object keeps only the other
        episodes.

        Args:
            n_steps (int, None): the number of leading steps the split-off part holds, or ``None`` for all of them;
            step (int): the step the split falls in: the episodes starting before it are split off, the ones starting
                after it are kept;
            consumed (Array, None): boolean mask selecting the environments whose episodes starting at ``step`` are
                split off, or ``None`` for none of them.

        Returns:
            A new ExtraInfo sharing the leading steps and holding the episodes split off.

        """
        extras = self.empty()
        extras._step_info = self._step_info if n_steps is None else self._step_info.get_view(slice(0, n_steps))
        extras._episode_info, self._episode_info = self._episode_info.split(step, consumed)
        extras._theta, self._theta = self._theta.split(step, consumed)

        return extras

    def keep_from(self, first_step):
        """
        Drop the steps before the given one, along with the episodes starting before it.

        Args:
            first_step (int): index of the first step to keep.

        """
        self._step_info.drop_before(first_step)
        self._episode_info.drop_before(first_step)
        self._theta.drop_before(first_step)

    def flatten(self, mask=None, n_steps=None):
        """
        Combine the environment dimension of the step information into the step one, keeping the entries the
        mask selects, and concatenate the episodes of every environment.

        Args:
            mask (Array, None): boolean mask selecting, for every step, the environments to keep;
            n_steps (int, None): number of entries the mask selects, counted from ``mask`` when ``None``.

        Returns:
            A single-environment ExtraInfo.

        """
        extras = ExtraInfo(1, self.backend_name, self._device, vectorized=False,
                           theta_backend=self._theta_backend_name, theta_device=self._theta_device)
        extras._step_info = self._step_info.flatten(mask, n_steps)
        extras._episode_info = self._episode_info.flatten()
        extras._theta = self._theta.flatten()

        return extras

    def reorder(self, index, starts):
        """
        Copy the information of a single environment with the steps reordered, and the episodes in the order of their
        first steps.

        Args:
            index (Array): the step placed at every position;
            starts (Array): whether the step placed at every position starts an episode.

        Returns:
            A copy with the steps and the episodes in the new order.

        """
        extras = self.copy()
        extras._step_info = self._step_info.get_view(index, copy=True)

        backend = ArrayBackend.get_array_backend_from(starts)
        stored_starts = backend.zeros(len(starts), dtype=bool, device=backend.get_device(starts))
        stored_starts[index] = starts
        episodes = (backend.cumsum(stored_starts * 1) - 1)[index]
        if len(self._episode_info) > 0:
            extras._episode_info = self._episode_info.select(episodes[backend.nonzero(starts, len(self._episode_info))])
        if len(self._theta) > 0:
            extras._theta = self._theta.select(episodes[backend.nonzero(starts, len(self._theta))])

        return extras

    def select_episodes(self, index):
        """
        Copy the information keeping only the given episodes.

        Args:
            index (Array): the episodes to keep, counting the episodes of every environment one after the other.

        Returns:
            A copy sharing the step information, holding only the given episodes.

        """
        extras = self.empty()
        extras._step_info = self._step_info
        if len(self._episode_info) > 0:
            extras._episode_info = self._episode_info.select(index)
        if len(self._theta) > 0:
            extras._theta = self._theta.select(index)

        return extras

    def empty(self):
        """
        Returns:
            A new ExtraInfo holding no content, shaped like this one.

        """
        return ExtraInfo(self._n_envs, self.backend_name, self._device, vectorized=self._vectorized,
                         theta_backend=self._theta_backend_name, theta_device=self._theta_device)

    def copy(self):
        """
        Returns:
            A new ExtraInfo holding the same content.

        """
        extras = self.empty()
        extras._step_info = self._step_info.copy()
        extras._episode_info = self._episode_info.copy()
        extras._theta = self._theta.copy()

        return extras

    def clear(self):
        """
        Drop all the stored content.

        """
        self._step_info.clear()
        self._episode_info.clear()
        self._theta.clear()

    @property
    def theta(self):
        """
        Returns:
            The policy parameters of every episode, stacked along the first axis, with the environments one after
            the other; ``None`` when there are none.

        """
        return self._theta.parse().get('theta')

    def _post_load(self, device):
        theta_backend = ArrayBackend.get_array_backend(self._theta_backend_name)
        self._theta_device = theta_backend.resolve_device(device)
