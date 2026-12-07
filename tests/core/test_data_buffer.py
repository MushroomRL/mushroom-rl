import pytest

from mushroom_rl.core import DataBuffer


def test_data_buffer():
    calls = [
        lambda: DataBuffer.clear(None),
        lambda: DataBuffer.to_backend(None, 'numpy'),
        lambda: DataBuffer.n_steps.fget(None),
        lambda: DataBuffer._create_layout(None, None, None, None),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            call()
