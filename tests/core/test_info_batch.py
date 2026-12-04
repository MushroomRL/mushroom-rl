import numpy as np
import pytest

from mushroom_rl.core import InfoBatch


def test_info_batch():
    values = {'a': np.array([1., 2., 3.]), 'b': np.array([4., 5., 6.])}
    masks = {'b': np.array([True, False, True])}
    info = InfoBatch(values, masks)

    assert len(info) == 2 and list(info) == ['a', 'b'] and 'a' in info and 'c' not in info
    assert info['a'] is values['a'] and info.get('c') is None
    assert dict(**info).keys() == {'a', 'b'}
    assert 'a' not in info.mask and info.mask['b'] is masks['b']
    assert np.array_equal(info['b'][info.mask['b']], np.array([4., 6.]))
    assert InfoBatch(dict(), dict()) == {}

    with pytest.raises(TypeError):
        info['c'] = values['a']
