from mushroom_rl.core.array_backend import ArrayBackend


def split_episodes(last, *arrays):
    """
    Split flat arrays into per-episode ones, zero-padding the episodes shorter than the longest.

    Args:
        last: the episode-end flags;
        *arrays: the arrays to split.

    Returns:
        The episode-end flags marking the final step of every episode, including a truncated last one,
        followed by each of the split arrays.

    """
    backend = ArrayBackend.get_array_backend_from(last)

    last = backend.copy(last)

    if len(last) > 0:
        last[-1] = True

    if last.sum().item() <= 1:
        return (last, *arrays)

    row_idx, colum_idx, n_episodes, max_episode_steps = _get_episode_idx(last, backend)
    episodes_arrays = []

    for array in (last, *arrays):
        device = backend.get_device(array)
        array_ep = backend.zeros(n_episodes, max_episode_steps, *array.shape[1:], dtype=array.dtype, device=device)

        array_ep[row_idx, colum_idx] = array
        episodes_arrays.append(array_ep)

    return tuple(episodes_arrays)


def batch_to_grid(mask, *arrays):
    """
    Place arrays holding one entry per active step of a grid of parallel environments, row by row, on the grid. It
    never synchronizes with the host.

    Args:
        mask: the mask of the grid, of shape ``(n_rows, n_envs)``, or ``None`` for a batch without a grid, whose
            arrays are returned unchanged;
        *arrays: the arrays to place.

    Returns:
        Each array, of shape ``(n_rows, n_envs, ...)``, zero on the inactive steps.

    """
    if mask is not None:
        backend = ArrayBackend.get_array_backend_from(mask)
        device = backend.get_device(mask)
        cells = backend.nonzero(mask, size=len(arrays[0]))
        grids = list()
        for array in arrays:
            grid = backend.zeros(mask.shape[0] * mask.shape[1], *array.shape[1:], dtype=array.dtype, device=device)
            grid[cells] = array
            grids.append(grid.reshape(tuple(mask.shape) + tuple(array.shape[1:])))
        arrays = grids
    return tuple(arrays)


def grid_to_batch(mask, n_steps, *grids):
    """
    Take the entries of the active steps of arrays placed on a grid of parallel environments, row by row. It never
    synchronizes with the host.

    Args:
        mask: the mask of the grid, of shape ``(n_rows, n_envs)``, or ``None`` for a batch without a grid, whose
            arrays are returned unchanged;
        n_steps (int): the number of active steps of ``mask``;
        *grids: the arrays placed on the grid, of shape ``(n_rows, n_envs, ...)``.

    Returns:
        The entries of each array, of shape ``(n_steps, ...)``, or of the array itself if a single one was given.

    """
    arrays = list(grids)
    if mask is not None:
        backend = ArrayBackend.get_array_backend_from(mask)
        cells = backend.nonzero(mask, size=n_steps)
        arrays = [grid.reshape((-1,) + tuple(grid.shape[2:]))[cells] for grid in arrays]
    return arrays if len(arrays) > 1 else arrays[0]


def _get_episode_idx(last, backend):
    device = backend.get_device(last)

    last = backend.copy(last)

    if len(last) > 0:
        last[-1] = True

    last_idx = backend.nonzero(last)
    n_episodes = len(last_idx)
    first_steps = backend.from_list([last_idx[0] + 1], device=device)
    episode_steps = backend.concatenate([first_steps, last_idx[1:] - last_idx[:-1]])
    max_episode_steps = int(episode_steps.max())

    start_idx = backend.concatenate([backend.zeros(1, dtype=int, device=device), last_idx[:-1] + 1])
    range_n_episodes = backend.arange(0, n_episodes, dtype=int, device=device)
    range_len = backend.arange(0, last.shape[0], dtype=int, device=device)
    row_idx = backend.repeat(range_n_episodes, episode_steps)
    colum_idx = range_len - start_idx[row_idx]

    return row_idx, colum_idx, n_episodes, max_episode_steps
