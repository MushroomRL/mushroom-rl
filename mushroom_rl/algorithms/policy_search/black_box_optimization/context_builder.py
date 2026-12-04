from mushroom_rl.core import MushroomObject


class ContextBuilder(MushroomObject):
    def __init__(self, context_shape=None):
        self._context_shape = context_shape

        super().__init__()

        self._add_save_attr(_context_shape='primitive')

    def __call__(self, initial_state, mask=None, **episode_info):
        """
        Build the context of the starting episodes.

        Args:
            initial_state (Array): the initial state of the episodes;
            mask (Array, None): with vectorized environments, the boolean mask of the environments starting an
                episode; ``None`` otherwise;
            **episode_info: the information reported when the episodes started.

        Returns:
            The context of the episodes, or ``None``.

        """
        return None

    @property
    def context_shape(self):
        return self._context_shape
