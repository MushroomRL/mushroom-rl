Data buffers and datasets
=========================

``DataBuffer`` is the base class of the storage of the transitions collected while an agent interacts with an
environment, keeping the environment data and the agent (policy state) data in their respective backends.
``Dataset`` is the interface of the datasets of whole episodes: ``Dataset(...)`` builds a ``StreamDataset``, one row
per step of a single environment, or a ``VectorizedDataset``, which handles data collected from parallel
environments. ``CircularBuffer`` is the fixed-capacity buffer of the replay memories, whose new steps overwrite the
oldest ones. ``DataBufferInfo`` carries the static information used to build them, and ``InfoBatch`` holds the
parsed step and episode information, with the mask of the reported entries.

.. automodule:: mushroom_rl.core.databuffer_info
    :private-members:

.. automodule:: mushroom_rl.core.databuffer
    :private-members:

.. automodule:: mushroom_rl.core.dataset
    :private-members:

.. automodule:: mushroom_rl.core.stream_dataset
    :private-members:

.. automodule:: mushroom_rl.core.vectorized_dataset
    :private-members:

.. automodule:: mushroom_rl.core.circular_buffer
    :private-members:

.. automodule:: mushroom_rl.core.info_batch
    :private-members:
