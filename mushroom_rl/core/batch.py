from dataclasses import dataclass, fields, KW_ONLY
from typing import Any


batch_dataclass = dataclass(slots=True, eq=False, frozen=True)


@batch_dataclass
class Batch:
    """
    Batch of transitions.

    Iterating over a batch yields the six transition arrays ``state, action, reward, next_state, absorbing, last``,
    so a batch can be unpacked as ``state, action, reward, next_state, absorbing, last = batch``. Every other field is
    accessed by name.

    The fields of a batch cannot be reassigned, while the arrays they hold can be modified in place.

    """
    state: Any
    action: Any
    reward: Any
    next_state: Any
    absorbing: Any
    last: Any
    _: KW_ONLY
    action_history: Any = None
    next_action_history: Any = None
    policy_state: Any = None
    next_policy_state: Any = None
    critic_state: Any = None
    critic_next_state: Any = None
    mask: Any = None

    def __post_init__(self):
        if self.critic_state is None:
            object.__setattr__(self, 'critic_state', self.state)
        if self.critic_next_state is None:
            object.__setattr__(self, 'critic_next_state', self.next_state)

    def __iter__(self):
        return iter((self.state, self.action, self.reward, self.next_state, self.absorbing, self.last))

    @classmethod
    def from_batch(cls, batch, **values):
        """
        Build a batch of this class holding the fields of another batch and the given ones.

        Args:
            batch (Batch): the batch whose fields are copied;
            **values: the values of the fields of this class that ``batch`` does not hold.

        Returns:
            The new batch, sharing the arrays of ``batch``.

        """
        return cls(**{f.name: getattr(batch, f.name) for f in fields(batch)}, **values)

    @property
    def state_arrays(self):
        """
        The state arrays of the batch: ``state`` and ``next_state``, followed by ``critic_state`` and
        ``critic_next_state`` when the batch holds a critic input.

        """
        arrays = (self.state, self.next_state)
        if self.critic_state is not self.state:
            arrays += (self.critic_state, self.critic_next_state)
        return arrays

    @property
    def action_arrays(self):
        """
        The action arrays of the batch: ``action``, followed by ``action_history`` and ``next_action_history`` when
        the batch holds them.

        """
        arrays = (self.action,)
        if self.action_history is not None:
            arrays += (self.action_history, self.next_action_history)
        return arrays

    @property
    def policy_state_arrays(self):
        """
        The policy state arrays of the batch: ``policy_state`` and ``next_policy_state`` when the batch holds them.

        """
        return () if self.policy_state is None else (self.policy_state, self.next_policy_state)

    @property
    def is_vectorized(self):
        """
        Whether the batch holds the active steps of a grid of parallel environments, row by row, with its ``mask``.

        """
        return self.mask is not None


@batch_dataclass
class PrioritizedBatch(Batch):
    """
    Batch of transitions sampled with priorities.

    It also holds the buffer positions ``idxs`` of the sampled transitions and their importance sampling ``weights``.

    """
    _: KW_ONLY
    idxs: Any = None
    weights: Any = None


@batch_dataclass
class SequenceBatch(Batch):
    """
    Batch of sequences, one per sample, zero-padded after the final step of each sequence.

    """
    _: KW_ONLY
    lengths: Any = None
