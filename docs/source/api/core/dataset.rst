Dataset
=======

The ``Dataset`` stores the transitions collected while an agent interacts with an environment, keeping the
environment data and the agent (policy state) data in their respective backends. ``DatasetInfo`` carries the
static information used to build it, and ``VectorizedDataset`` handles data collected from parallel environments.
``InfoBatch`` holds the parsed step and episode information, with the mask of the reported entries.

.. automodule:: mushroom_rl.core.databuffer_info
    :private-members:

.. automodule:: mushroom_rl.core.data_buffer
    :private-members:

.. automodule:: mushroom_rl.core.dataset
    :private-members:

.. automodule:: mushroom_rl.core.stream_dataset
    :private-members:

.. automodule:: mushroom_rl.core.circular_buffer
    :private-members:

.. automodule:: mushroom_rl.core.vectorized_dataset
    :private-members:

.. automodule:: mushroom_rl.core.info_batch
    :private-members:
