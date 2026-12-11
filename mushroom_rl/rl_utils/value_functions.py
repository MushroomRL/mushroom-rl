import torch

from mushroom_rl.core.array_backend import ArrayBackend
from mushroom_rl.utils.episodes import batch_to_grid, grid_to_batch


def compute_advantage_montecarlo(V, batch, gamma):
    """
    Function to estimate the advantage and new value function target
    over a dataset. The value function is estimated using rollouts
    (Monte Carlo estimation). The previous-action windows of ``batch`` are passed to ``V`` as ``action_history``.
    When the batch holds a critic input, ``V`` is evaluated on it.

    Args:
        V (Approximator): the current value function approximator;
        batch (Batch): the transitions; with a ``mask``, the active steps of a grid of parallel environments, row by
            row;
        gamma (float): the discount factor of the considered problem.
    Returns:
        The new estimate for the value function of the next state
        and the advantage function.
    """
    with torch.no_grad():
        v = V(batch.critic_state, action_history=batch.action_history)
        assert v.ndim == 1, 'V must return one scalar per sample: declare output_shape=().'

        q_end = V(batch.critic_next_state, action_history=batch.next_action_history)
        end, q_end, reward, absorbing = batch_to_grid(batch.mask, batch.last > 0, q_end, batch.reward,
                                                      batch.absorbing > 0)
        end[-1].fill_(True)
        q = discounted_reverse_sum(reward + gamma * (end & ~absorbing) * q_end, gamma, end | absorbing)
        q = grid_to_batch(batch.mask, len(v), q).to(torch.float32)

        return q, q - v


def compute_advantage(V, batch, gamma):
    """
    Function to estimate the advantage and new value function target
    over a dataset. The value function is estimated using bootstrapping. The previous-action windows of ``batch`` are
    passed to ``V`` as ``action_history``. When the batch holds a critic input, ``V`` is evaluated on it.

    Args:
        V (Approximator): the current value function approximator;
        batch (Batch): the transitions;
        gamma (float): the discount factor of the considered problem.
    Returns:
        The new estimate for the value function of the next state and the advantage function.
    """
    with torch.no_grad():
        v = V(batch.critic_state, action_history=batch.action_history)
        assert v.ndim == 1, 'V must return one scalar per sample: declare output_shape=().'
        v_next = V(batch.critic_next_state, action_history=batch.next_action_history) * ~batch.absorbing

        q = batch.reward + gamma * v_next
        adv = q - v
        return q, adv


def compute_gae(V, batch, gamma, lam):
    """
    Function to compute Generalized Advantage Estimation (GAE)
    and new value function target over a dataset.

    "High-Dimensional Continuous Control Using Generalized
    Advantage Estimation".
    Schulman J. et al. 2016.

    The previous-action windows of ``batch`` are passed to ``V`` as ``action_history``. When the batch holds a critic
    input, ``V`` is evaluated on it.

    Args:
        V (Approximator): the current value function approximator;
        batch (Batch): the transitions of whole trajectories, i.e. the next state of every step that does not end an
            episode is the state of the following step; with a ``mask``, the active steps of a grid of parallel
            environments, row by row;
        gamma (float): the discount factor of the considered problem;
        lam (float): the value for the lamba coefficient used by GEA algorithm.
    Returns:
        The new estimate for the value function of the next state
        and the estimated generalized advantage.
    """
    with torch.no_grad():
        v = V(batch.critic_state, action_history=batch.action_history)
        assert v.ndim == 1, 'V must return one scalar per sample: declare output_shape=().'

        v_end = V(batch.critic_next_state, action_history=batch.next_action_history)
        end, v_time, v_end, reward, absorbing = batch_to_grid(batch.mask, batch.last > 0, v, v_end, batch.reward,
                                                              batch.absorbing > 0)
        end[-1].fill_(True)
        v_next = torch.where(end, v_end, torch.cat([v_time[1:], torch.zeros_like(v_time[:1])]))
        delta = (reward - v_time + ~absorbing * gamma * v_next).to(v.dtype)
        gen_adv = discounted_reverse_sum(delta, gamma * lam, end)
        gen_adv = grid_to_batch(batch.mask, len(v), gen_adv)

        return gen_adv + v, gen_adv


def discounted_reverse_sum(values, discount, reset):
    """
    Compute, for every step, the sum of the values from that step to the final step of its segment, discounted by
    ``discount`` for every step along the first axis: ``x[k] = values[k] + discount * x[k + 1]``, where the sum
    restarts after every step flagged by ``reset`` and after the final step. It never synchronizes with the host.

    Args:
        values: the values to sum, of shape ``(n_steps, ...)``;
        discount (float): the discount factor;
        reset: the flags marking the final step of every segment, of the same shape as ``values``.

    Returns:
        The discounted sums, of the same shape as ``values``.

    """
    backend = ArrayBackend.get_array_backend_from(values)
    ones = backend.ones_like(values, dtype=values.dtype, device=backend.get_device(values))
    factors = backend.where(reset, 0., discount * ones)
    sums = backend.copy(values)
    n_passes = max(len(values) - 1, 0).bit_length()
    for i in range(n_passes):
        shift = 2 ** i
        sums[:-shift] += factors[:-shift] * sums[shift:]
        if i < n_passes - 1:
            factors[:-shift] = factors[:-shift] * factors[shift:]
    return sums
