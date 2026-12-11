import pytest

from mushroom_rl.core import DataBuffer


def test_databuffer():
    calls = [
        lambda: DataBuffer.to_backend(None, 'numpy'),
        lambda: DataBuffer._create_layout(None, None, None, None),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            call()
