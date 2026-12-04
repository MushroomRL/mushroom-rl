import copy
from collections import deque
import numpy as np
import torch

from mushroom_rl.utils.torch_utils import TorchUtils


class ArrayBackend(object):
    """
    Interface for the array backends used across MushroomRL. A backend abstracts the array type used to store
    and manipulate data (states, actions, rewards, ...) so that the same code can run on different array
    libraries. Three backends are provided: :class:`NumpyBackend`, :class:`TorchBackend` and
    :class:`ListBackend`, selected by name through :meth:`get_array_backend`.

    """
    @staticmethod
    def get_backend_name():
        """
        Returns:
            The name of the backend (``'numpy'``, ``'torch'`` or ``'list'``).

        """
        raise NotImplementedError

    @staticmethod
    def get_backend_serialization():
        """
        Returns:
            The name of the ``MushroomObject`` save method (see ``_add_save_attr``) to use for attributes
            stored in this backend's array type, i.e. ``'numpy'`` or ``'torch'``. Backends with no dedicated
            save method (e.g. :class:`ListBackend`) return the name of another backend able to serialize
            their data instead (``'numpy'``).

        """
        raise NotImplementedError

    @staticmethod
    def get_container_serialization():
        """
        Returns:
            The name of the ``MushroomObject`` save method (see ``_add_save_attr``) to use for attributes holding
            containers (dictionaries, lists, deques) of this backend's arrays, i.e. ``'torch'`` or ``'pickle'``.

        """
        raise NotImplementedError

    @staticmethod
    def get_array_backend(backend_name):
        """
        Args:
            backend_name (str): name of the backend, one of ``'numpy'``, ``'torch'`` or ``'list'``.

        Returns:
            The :class:`ArrayBackend` subclass registered under ``backend_name``.

        """
        assert isinstance(backend_name, str), f"Backend has to be string, not {type(backend_name).__name__}."
        if backend_name == 'numpy':
            return NumpyBackend
        elif backend_name == 'torch':
            return TorchBackend
        elif backend_name == 'list':
            return ListBackend
        else:
            raise ValueError(f"Unknown backend {backend_name}.")

    @staticmethod
    def get_array_backend_from(array):
        """
        Args:
            array (object): an array produced by one of the supported backends (a NumPy ``ndarray``, a PyTorch
                ``Tensor``, or a ``list``/``deque``).

        Returns:
            The :class:`ArrayBackend` subclass handling the type of ``array``.

        """
        if isinstance(array, np.ndarray):
            return NumpyBackend
        elif isinstance(array, torch.Tensor):
            return TorchBackend
        elif isinstance(array, (list, deque)):
            return ListBackend
        else:
            raise ValueError(f"Unknown backend for type {type(array)}.")

    @classmethod
    def check_device(cls, device):
        """
        Validate the device requested by the caller and resolve the device to be used.

        Args:
            device: device requested by the caller, or ``None`` to use the default one.

        Returns:
            The device to be used, i.e. ``None`` for the backends that do not support devices. Backends that
            do support devices (i.e. :class:`TorchBackend`) override this method to resolve their default
            device instead of raising.

        Raises:
            ValueError: if ``device`` is not ``None`` and the backend does not support devices.

        """
        if device is not None:
            raise ValueError(f"Device can not be set for {cls.get_backend_name()} backend.")

        return None

    @staticmethod
    def supports_devices():
        """
        Returns:
            Whether the arrays of the backend can be placed on a device.

        """
        return False

    @staticmethod
    def get_device(array):
        """
        Args:
            array: an array in this backend's format.

        Returns:
            The device ``array`` is stored on, or ``None`` for the backends that do not support devices.

        """
        return None

    @classmethod
    def resolve_device(cls, device):
        """
        Resolve the device to be used for a requested one, ignoring the request for the backends that do not
        support devices.

        Args:
            device: device requested by the caller, or ``None`` to use the default one.

        Returns:
            The device to be used, i.e. ``None`` for the backends that do not support devices.

        """
        return cls.check_device(device if cls.supports_devices() else None)

    @classmethod
    def same_device(cls, device_a, device_b):
        """
        Args:
            device_a: a device of this backend, or ``None`` for the default one;
            device_b: another device of this backend, or ``None`` for the default one.

        Returns:
            Whether the two devices are the same one.

        Raises:
            ValueError: if a device is not ``None`` and the backend does not support devices.

        """
        return cls.check_device(device_a) == cls.check_device(device_b)

    @classmethod
    def convert(cls, *arrays, to=None, backend=None, device=None):
        """
        Convert one or more arrays from their current backend to another one.

        Args:
            *arrays: one or more arrays to convert;
            to (str, None): name of the destination backend. If ``None``, the backend calling this method
                (``cls``) is used;
            backend (ArrayBackend, None): backend of the input arrays. If ``None``, it is autodetected from
                the first element of ``arrays``;
            device (str, None): device the converted arrays are placed on, or ``None`` for the default one.
                Only allowed when converting to torch.

        Returns:
            The converted array, or a tuple of converted arrays if more than one was passed in ``arrays``.

        """
        if to is None:
            to = cls.get_backend_name()
        if backend is None:
            backend = ArrayBackend.get_array_backend_from(arrays[0])
        ArrayBackend.get_array_backend(to).check_device(device)

        if to == 'numpy':
            converted = backend.arrays_to_numpy(*arrays)
        elif to == 'torch':
            converted = backend.arrays_to_torch(*arrays, device=device)
        else:
            converted = backend.arrays_to_list(*arrays)

        return converted if len(arrays) > 1 else converted[0]

    @staticmethod
    def convert_to_backend(backend, array, device=None):
        """
        Convert a single array from another backend into this backend's native array type. Unlike
        :meth:`convert`, this is a static method called on the destination backend, taking the source backend
        as an explicit positional argument, e.g. ``TorchBackend.convert_to_backend(NumpyBackend, array)``
        converts a NumPy ``array`` into a PyTorch ``Tensor``.

        Args:
            backend (ArrayBackend): the backend ``array`` currently belongs to;
            array: the array to convert.

        Returns:
            ``array`` converted into this backend's native format.

        """
        raise NotImplementedError

    @classmethod
    def convert_mask(cls, *masks, to=None, backend=None, device=None):
        """
        Convert one or more boolean masks from their current backend to the one the destination backend uses
        for masks, which is not necessarily the one it uses for arrays.

        Args:
            *masks: one or more masks to convert;
            to (str, None): name of the destination backend. If ``None``, the backend calling this method
                (``cls``) is used;
            backend (ArrayBackend, None): backend of the input masks. If ``None``, it is autodetected from
                the first element of ``masks``;
            device (str, None): device the converted masks are placed on, or ``None`` for the default one.

        Returns:
            The converted mask, or a tuple of converted masks if more than one was passed in ``masks``.

        """
        if to is None:
            to = cls.get_backend_name()
        if backend is None:
            backend = ArrayBackend.get_array_backend_from(masks[0])

        destination = ArrayBackend.get_array_backend(to)
        converted = tuple(destination.convert_to_backend_mask(backend, mask, device) for mask in masks)

        return converted if len(masks) > 1 else converted[0]

    @classmethod
    def convert_to_backend_mask(cls, backend, mask, device=None):
        """
        Convert a single boolean mask from another backend into the array type this backend uses for masks.
        Like :meth:`convert_to_backend`, it is called on the destination backend and takes the source backend
        as an explicit positional argument. Backends whose masks are not of their own array type override it.

        Args:
            backend (ArrayBackend): the backend ``mask`` currently belongs to;
            mask: the mask to convert;
            device (str, None): device the converted mask is placed on, or ``None`` for the default one.

        Returns:
            ``mask`` converted into the array type this backend uses for masks.

        """
        return cls.convert_to_backend(backend, mask, device)

    @classmethod
    def arrays_to_numpy(cls, *arrays):
        """
        Args:
            *arrays: one or more arrays in this backend's format.

        Returns:
            A tuple with the arrays converted to NumPy ``ndarray``.

        """
        return tuple(cls.to_numpy(array) for array in arrays)

    @classmethod
    def arrays_to_torch(cls, *arrays, device=None):
        """
        Args:
            *arrays: one or more arrays in this backend's format;
            device (str, None): device the results are placed on, or ``None`` for the default one.

        Returns:
            A tuple with the arrays converted to PyTorch ``Tensor``.

        """
        return tuple(cls.to_torch(array, device=device) for array in arrays)

    @classmethod
    def arrays_to_list(cls, *arrays):
        """
        Args:
            *arrays: one or more arrays in this backend's format.

        Returns:
            A tuple with the arrays converted to plain Python ``list``.

        """
        return tuple(cls.to_list(array) for array in arrays)

    @staticmethod
    def to_numpy(array):
        """
        Args:
            array: an array in this backend's format.

        Returns:
            ``array`` converted to a NumPy ``ndarray``.

        """
        raise NotImplementedError

    @staticmethod
    def to_torch(array, device=None):
        """
        Args:
            array: an array in this backend's format;
            device (str, None): torch device the result is placed on, or ``None`` for the default one.

        Returns:
            ``array`` converted to a PyTorch ``Tensor``.

        """
        raise NotImplementedError

    @staticmethod
    def to_list(array):
        """
        Args:
            array: an array in this backend's format.

        Returns:
            ``array`` converted to a plain Python ``list``.

        """
        raise NotImplementedError

    @classmethod
    def as_array(cls, array, device=None):
        """
        Cast ``array`` to this backend's native array type without changing its backend, materializing it if
        needed (e.g. wrapping a plain Python list into a NumPy/PyTorch array).

        Args:
            array: an array-like object;
            device (str, None): device the result is placed on, or ``None`` for this backend's default one.

        Returns:
            ``array`` as a native object of this backend.

        Raises:
            ValueError: if ``device`` is not ``None`` and the backend does not support devices.

        """
        raise NotImplementedError

    @classmethod
    def from_list(cls, array, device=None):
        """
        Build a backend array from a plain Python list (the inverse of :meth:`to_list`).

        Args:
            array (list): a plain Python list;
            device (str, None): device the result is placed on, or ``None`` for this backend's default one.

        Returns:
            ``array`` converted to this backend's native array type.

        """
        raise NotImplementedError

    @staticmethod
    def to_backend_dtype(dtype):
        """
        Args:
            dtype: a dtype specification, either native to this backend or to another supported backend (e.g.
                a NumPy ``dtype`` or a PyTorch ``dtype``).

        Returns:
            ``dtype`` converted to this backend's native dtype representation.

        """
        raise NotImplementedError

    @staticmethod
    def empty(shape, device=None, dtype=None):
        """
        Args:
            shape: shape of the array to create;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`;
            dtype: data type of the array, or ``None`` for the backend's default one. Ignored by
                :class:`ListBackend`.

        Returns:
            A new, uninitialized array of the given ``shape``.

        """
        raise NotImplementedError

    @classmethod
    def full(cls, shape, value, device=None):
        """
        Args:
            shape: shape of the array to create;
            value: fill value;
            device (str, None): device the result is placed on, or ``None`` for this backend's default one.

        Returns:
            A new array of the given ``shape``, filled with ``value``.

        """
        raise NotImplementedError

    @classmethod
    def zeros(cls, *dims, dtype, device=None):
        """
        Args:
            *dims: shape of the array to create;
            dtype: data type of the array;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            A new array of shape ``dims`` filled with zeros.

        """
        raise NotImplementedError

    @classmethod
    def ones(cls, *dims, dtype, device=None):
        """
        Args:
            *dims: shape of the array to create;
            dtype: data type of the array;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            A new array of shape ``dims`` filled with ones.

        """
        raise NotImplementedError

    @classmethod
    def zeros_like(cls, array, dtype, device=None):
        """
        Args:
            array: array whose shape is used for the new array;
            dtype: data type of the array;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            A new array with the same shape as ``array``, filled with zeros.

        """
        raise NotImplementedError

    @classmethod
    def ones_like(cls, array, dtype, device=None):
        """
        Args:
            array: array whose shape is used for the new array;
            dtype: data type of the array;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            A new array with the same shape as ``array``, filled with ones.

        """
        raise NotImplementedError

    @staticmethod
    def arange(start, stop, step=1, dtype=None, device=None):
        """
        Args:
            start: start of the interval;
            stop: end of the interval (exclusive);
            step (1): spacing between values;
            dtype (None): data type of the array;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            An array with evenly spaced values within the given interval.

        """
        raise NotImplementedError

    @classmethod
    def masked_init(cls, mask, values, device=None):
        """
        Build an array of shape ``(len(mask), *values.shape[1:])`` where the entries selected by ``mask`` are
        filled, in order, with ``values``, and the remaining entries are left uninitialized.

        Args:
            mask: a boolean array of shape ``(N,)``;
            values: an array of shape ``(M, ...)``, with ``M`` equal to the number of ``True`` entries in
                ``mask``;
            device (str, None): device the result is placed on, or ``None`` for this backend's default one.

        Returns:
            An array of shape ``(N, ...)`` with ``values`` scattered at the positions where ``mask`` is
            ``True``. The scattered entries are independent of ``values`` (:class:`NumpyBackend`/
            :class:`TorchBackend` copy the underlying numeric buffer; :class:`ListBackend` deep-copies each
            scattered element, since it can hold nested/ragged Python containers).

        """
        raise NotImplementedError

    @staticmethod
    def shape(array):
        """
        Args:
            array: an array.

        Returns:
            The shape of ``array``, as a tuple.

        """
        raise NotImplementedError

    @staticmethod
    def size(arr):
        """
        Args:
            arr: an array.

        Returns:
            The total number of elements in ``arr``.

        """
        raise NotImplementedError

    @staticmethod
    def none():
        """
        Returns:
            This backend's representation of a missing value (``nan`` for :class:`NumpyBackend` and
            :class:`TorchBackend`, ``None`` for :class:`ListBackend`).

        """
        raise NotImplementedError

    @staticmethod
    def inf():
        """
        Returns:
            This backend's representation of positive infinity.

        """
        raise NotImplementedError

    @staticmethod
    def copy(array):
        """
        Args:
            array: an array.

        Returns:
            An independent copy of ``array``. For :class:`NumpyBackend`/:class:`TorchBackend` this is a
            shallow copy of the underlying numeric buffer, which is sufficient since they only ever hold
            regular numeric data. :class:`ListBackend` performs a deep copy instead, since it can hold
            nested/ragged Python containers whose inner elements a shallow copy would still alias.

        """
        raise NotImplementedError

    @staticmethod
    def squeeze(array, dim):
        """
        Args:
            array: an array;
            dim: dimension(s) to remove, must have size 1. If ``None``, all size-1 dimensions are removed.

        Returns:
            ``array`` with the size-1 dimension(s) removed.

        """
        raise NotImplementedError

    @staticmethod
    def expand_dims(array, dim):
        """
        Args:
            array: an array;
            dim: position where the new axis is inserted.

        Returns:
            ``array`` with a new size-1 axis inserted at position ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def atleast_2d(array):
        """
        Args:
            array: an array.

        Returns:
            ``array`` reshaped so that it has at least two dimensions.

        """
        raise NotImplementedError

    @staticmethod
    def repeat(array, repeats):
        """
        Args:
            array: an array;
            repeats: number of times each element is repeated.

        Returns:
            ``array`` with each element repeated ``repeats`` times.

        """
        raise NotImplementedError

    @staticmethod
    def stack(lst, dim):
        """
        Args:
            lst: a list of arrays with the same shape;
            dim: dimension along which the arrays are stacked.

        Returns:
            The arrays in ``lst`` stacked along a new dimension ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def concatenate(list_of_arrays, dim):
        """
        Args:
            list_of_arrays: a list of arrays to concatenate;
            dim: dimension along which the arrays are concatenated.

        Returns:
            The arrays in ``list_of_arrays`` concatenated along ``dim``.

        """
        raise NotImplementedError

    @classmethod
    def concatenate_arrays(cls, list_of_arrays, dim=0):
        """
        :meth:`concatenate` for numeric arrays: the result is an array even when this backend stores its data as
        lists.

        Args:
            list_of_arrays: a list of numeric arrays to concatenate;
            dim (int, 0): dimension along which the arrays are concatenated.

        Returns:
            The arrays in ``list_of_arrays`` concatenated along ``dim``.

        """
        return cls.concatenate(list_of_arrays, dim)

    @staticmethod
    def flatten(array):
        """
        Merge the first two axes of an array into a single leading axis, grouping the result by the second
        axis and ordering it by the first axis within each group (i.e. all entries with index 0 along the
        second axis, in order of their index along the first axis, then all entries with index 1 along the
        second axis, ...). This differs from a plain row-major reshape, which would order elements by the
        first axis first.

        Args:
            array: an array of shape ``(A, B, ...)``.

        Returns:
            ``array`` reshaped to ``(A * B, ...)``.

        """
        raise NotImplementedError

    @staticmethod
    def pack_padded_sequence(array, mask):
        """
        Select the entries of an array marked by a boolean mask over its first two axes, and concatenate them
        into a single leading axis, grouped by the second axis and ordered by the first axis within each
        group (i.e. all selected entries with index 0 along the second axis, in order of their index along
        the first axis, then all selected entries with index 1 along the second axis, ...).

        Args:
            array: an array of shape ``(A, B, ...)``;
            mask: a boolean array of shape ``(A, B)`` marking the entries of ``array`` to keep.

        Returns:
            The entries of ``array`` selected by ``mask``, concatenated in the order described above.

        """
        raise NotImplementedError

    @staticmethod
    def masked_select(array, mask, size=None):
        """
        Select the entries of an array marked by a boolean mask over its first axis.

        Args:
            array: an array of shape ``(N, ...)``;
            mask: a boolean array of shape ``(N,)``;
            size (int, None): the number of ``True`` entries in ``mask``, when known; with the torch backend, the
                entries are then selected without synchronizing with the host.

        Returns:
            An array of shape ``(M, ...)``, with ``M`` equal to the number of ``True`` entries in ``mask``,
            holding the selected entries in the order they appear in ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def masked_assign(array, mask, values, size=None):
        """
        Overwrite in place the entries of an array marked by a boolean mask over its first axis.

        Args:
            array: an array of shape ``(N, ...)``;
            mask: a boolean array of shape ``(N,)``;
            values: an array of shape ``(M, ...)``, with ``M`` equal to the number of ``True`` entries in
                ``mask``, whose entries are written, in order, at the marked positions. The written entries
                are independent of ``values`` (:class:`NumpyBackend`/:class:`TorchBackend` copy the underlying
                numeric buffer; :class:`ListBackend` deep-copies each written element, since it can hold
                nested/ragged Python containers);
            size (int, None): the number of ``True`` entries in ``mask``, when known; with the torch backend, the
                entries are then written without synchronizing with the host.

        """
        raise NotImplementedError

    @staticmethod
    def where(cond, x=None, y=None):
        """
        Args:
            cond: a boolean array/condition;
            x (None): array of values to select where ``cond`` is ``True``;
            y (None): array of values to select where ``cond`` is ``False``.

        Returns:
            If ``x`` and ``y`` are ``None``, the indices where ``cond`` is ``True``. Otherwise, an array with
            elements taken from ``x`` where ``cond`` is ``True`` and from ``y`` elsewhere.

        """
        raise NotImplementedError

    @staticmethod
    def nonzero(array, size=None):
        """
        Args:
            array: an array;
            size (int, None): the number of nonzero elements of ``array``, when known; with the torch backend, the
                indices are then found without synchronizing with the host.

        Returns:
            The indices of the nonzero elements of the flattened ``array``, as a one-dimensional array.

        """
        raise NotImplementedError

    @staticmethod
    def abs(array):
        """
        Args:
            array: an array.

        Returns:
            The element-wise absolute value of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def exp(array):
        """
        Args:
            array: an array.

        Returns:
            The element-wise exponential of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def sqrt(array):
        """
        Args:
            array: an array.

        Returns:
            The element-wise square root of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def clip(array, min, max):
        """
        Args:
            array: an array;
            min: lower bound;
            max: upper bound.

        Returns:
            ``array`` with values clipped to the ``[min, max]`` range.

        """
        raise NotImplementedError

    @staticmethod
    def sum(array, dim=None):
        """
        Args:
            array: an array;
            dim (None): dimension along which the sum is computed. If ``None``, the sum over the whole array
                is returned.

        Returns:
            The sum of ``array`` along ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def cumsum(array, dim=0):
        """
        Args:
            array: an array;
            dim (int, 0): dimension along which the cumulative sum is computed.

        Returns:
            The cumulative sum of ``array`` along ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def searchsorted(sorted_array, values, side='left'):
        """
        Args:
            sorted_array: a 1-D array sorted in ascending order;
            values: the values to locate;
            side (str, 'left'): with ``'left'``, the first index whose element is greater than or equal to the value
                is returned; with ``'right'``, the first index whose element is strictly greater.

        Returns:
            For each value, the index at which it would be inserted in ``sorted_array`` to keep it sorted.

        """
        raise NotImplementedError

    @staticmethod
    def median(array):
        """
        Args:
            array: an array.

        Returns:
            The median of the elements of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def argsort(array):
        """
        Args:
            array: a one-dimensional array.

        Returns:
            The indices that sort ``array`` in ascending order, equal elements keeping their order.

        """
        raise NotImplementedError

    @staticmethod
    def max(array, dim=None):
        """
        Args:
            array: an array;
            dim (None): dimension along which the maximum is computed. If ``None``, the maximum over the
                whole array is returned.

        Returns:
            The maximum value(s) of ``array`` along ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def min(array, dim=None):
        """
        Args:
            array: an array;
            dim (None): dimension along which the minimum is computed. If ``None``, the minimum over the
                whole array is returned.

        Returns:
            The minimum value(s) of ``array`` along ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def norm(array, ord=None, dim=None):
        """
        Args:
            array: an array;
            ord (None): order of the norm (see ``numpy.linalg.norm``/``torch.linalg.norm`` for the accepted
                values). If ``None``, the default order for the underlying library is used;
            dim (None): dimension along which the norm is computed. If ``None``, the norm of the flattened
                array is returned.

        Returns:
            The norm of ``array`` along ``dim``.

        """
        raise NotImplementedError

    @staticmethod
    def diag(array):
        """
        Args:
            array: a vector.

        Returns:
            The square matrix having ``array`` on the diagonal and zeros elsewhere.

        """
        raise NotImplementedError

    @staticmethod
    def diagonal(array):
        """
        Args:
            array: a square matrix.

        Returns:
            The vector of the diagonal elements of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def cholesky(array):
        """
        Args:
            array: a symmetric positive definite matrix.

        Returns:
            The lower triangular Cholesky factor of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def inv(array):
        """
        Args:
            array: a square invertible matrix.

        Returns:
            The inverse of ``array``.

        """
        raise NotImplementedError

    @staticmethod
    def maximum(x, y):
        """
        Args:
            x: an array;
            y: an array.

        Returns:
            The element-wise maximum of ``x`` and ``y``.

        """
        raise NotImplementedError

    @staticmethod
    def minimum(x, y):
        """
        Args:
            x: an array;
            y: an array.

        Returns:
            The element-wise minimum of ``x`` and ``y``.

        """
        raise NotImplementedError

    @staticmethod
    def logical_and(x, y):
        """
        Args:
            x: a boolean array;
            y: a boolean array.

        Returns:
            The element-wise logical AND of ``x`` and ``y``.

        """
        raise NotImplementedError

    @staticmethod
    def rand(*dims, device=None):
        """
        Args:
            *dims: shape of the array to create;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            An array of shape ``dims`` sampled uniformly in ``[0, 1)``.

        """
        raise NotImplementedError

    @staticmethod
    def randint(low, high, size, device=None):
        """
        Args:
            low: lowest (inclusive) integer to be drawn;
            high: highest (exclusive) integer to be drawn;
            size: shape of the array to create;
            device (None): device the array should be allocated on. Only meaningful for :class:`TorchBackend`.

        Returns:
            An array of shape ``size`` with random integers in ``[low, high)``.

        """
        raise NotImplementedError

    @staticmethod
    def multinomial(p):
        """
        Args:
            p: the probabilities of the categories, summing to one along the last dimension: a 1D array, or a 2D
                array holding one distribution per row.

        Returns:
            The sampled indices: an array of shape ``(1,)`` for a 1D ``p``, of shape ``(n, 1)`` for a ``p`` with
            ``n`` rows, one index per row.

        """
        raise NotImplementedError

    @classmethod
    def uniform(cls, low, high, device=None):
        """
        Args:
            low: lower bound(s) of the uniform distribution;
            high: upper bound(s) of the uniform distribution;
            device (str, None): device the result is placed on, or ``None`` for this backend's default one.

        Returns:
            An array sampled uniformly between ``low`` and ``high``.

        """
        raise NotImplementedError


class NumpyBackend(ArrayBackend):
    """
    Array backend storing data in NumPy ``ndarray`` objects. It is the default backend for CPU-based
    environments and agents.

    """
    _DTYPE_MAP = {
        torch.bool:    np.dtype('bool'),
        torch.uint8:   np.dtype('uint8'),
        torch.int8:    np.dtype('int8'),
        torch.int16:   np.dtype('int16'),
        torch.int32:   np.dtype('int32'),
        torch.int64:   np.dtype('int64'),
        torch.float16: np.dtype('float16'),
        torch.float32: np.dtype('float32'),
        torch.float64: np.dtype('float64'),
    }

    @staticmethod
    def get_backend_name():
        return 'numpy'

    @staticmethod
    def get_backend_serialization():
        return 'numpy'

    @staticmethod
    def get_container_serialization():
        return 'pickle'

    @classmethod
    def convert_to_backend(cls, backend, array, device=None):
        cls.check_device(device)
        return backend.to_numpy(array)

    @staticmethod
    def to_numpy(array):
        return array

    @staticmethod
    def to_torch(array, device=None):
        if array is None:
            return None
        torch_dtype = TorchBackend.to_backend_dtype(array.dtype)
        return torch.as_tensor(array, dtype=torch_dtype, device=TorchBackend.check_device(device))

    @staticmethod
    def to_list(array):
        return array.tolist()

    @classmethod
    def as_array(cls, array, device=None):
        cls.check_device(device)
        return np.asarray(array)

    @classmethod
    def from_list(cls, array, device=None):
        cls.check_device(device)
        return np.array(array)

    @classmethod
    def to_backend_dtype(cls, dtype):
        if isinstance(dtype, np.dtype):
            return dtype
        if isinstance(dtype, torch.dtype):
            return cls._DTYPE_MAP[dtype]
        return np.dtype(dtype)

    @staticmethod
    def empty(shape, device=None, dtype=None):
        return np.empty(shape, dtype=dtype)

    @classmethod
    def full(cls, shape, value, device=None):
        cls.check_device(device)
        return np.full(shape, value)

    @classmethod
    def zeros(cls, *dims, dtype=float, device=None):
        cls.check_device(device)
        return np.zeros(dims, dtype=dtype)

    @classmethod
    def ones(cls, *dims, dtype=float, device=None):
        cls.check_device(device)
        return np.ones(dims, dtype=dtype)

    @classmethod
    def zeros_like(cls, array, dtype=float, device=None):
        cls.check_device(device)
        return np.zeros_like(array, dtype=dtype)

    @classmethod
    def ones_like(cls, array, dtype=float, device=None):
        cls.check_device(device)
        return np.ones_like(array, dtype=dtype)

    @classmethod
    def arange(cls, start, stop, step=1, dtype=None, device=None):
        cls.check_device(device)
        return np.arange(start, stop, step, dtype=dtype)

    @classmethod
    def masked_init(cls, mask, values, device=None):
        cls.check_device(device)
        result = np.empty((mask.shape[0],) + values.shape[1:])
        result[mask] = values
        return result

    @staticmethod
    def shape(array):
        return array.shape

    @staticmethod
    def size(arr):
        return np.size(arr)

    @staticmethod
    def none():
        return np.nan

    @staticmethod
    def inf():
        return np.inf

    @staticmethod
    def copy(array):
        return array.copy()

    @staticmethod
    def squeeze(array, dim=None):
        return np.squeeze(array, axis=dim)

    @staticmethod
    def expand_dims(array, dim):
        return np.expand_dims(array, axis=dim)

    @staticmethod
    def atleast_2d(array):
        return np.atleast_2d(array)

    @staticmethod
    def repeat(array, repeats):
        return np.repeat(array, repeats)

    @staticmethod
    def stack(lst, dim):
        return np.stack(lst, axis=dim)

    @staticmethod
    def concatenate(list_of_arrays, dim=0):
        return np.concatenate(list_of_arrays, axis=dim)

    @staticmethod
    def flatten(array):
        shape = array.shape
        new_shape = (shape[0] * shape[1],) + shape[2:]
        return array.reshape(new_shape, order='F')

    @staticmethod
    def pack_padded_sequence(array, mask):
        return np.swapaxes(array, 0, 1)[np.swapaxes(mask, 0, 1)]

    @staticmethod
    def masked_select(array, mask, size=None):
        return array[mask]

    @staticmethod
    def masked_assign(array, mask, values, size=None):
        array[mask] = values

    @staticmethod
    def where(cond, x=None, y=None):
        assert (x is None) == (y is None), "Either both or neither of x and y should be given."
        if x is None:
            return np.where(cond)
        else:
            return np.where(cond, x, y)

    @staticmethod
    def nonzero(array, size=None):
        return np.flatnonzero(array)

    @staticmethod
    def abs(array):
        return np.abs(array)

    @staticmethod
    def exp(array):
        return np.exp(array)

    @staticmethod
    def sqrt(array):
        return np.sqrt(array)

    @staticmethod
    def clip(array, min, max):
        return np.clip(array, min, max)

    @staticmethod
    def sum(array, dim=None):
        return np.sum(array, axis=dim)

    @staticmethod
    def cumsum(array, dim=0):
        return np.cumsum(array, axis=dim)

    @staticmethod
    def searchsorted(sorted_array, values, side='left'):
        return np.searchsorted(sorted_array, values, side=side)

    @staticmethod
    def median(array):
        return np.median(array)

    @staticmethod
    def argsort(array):
        return np.argsort(array, kind='stable')

    @staticmethod
    def max(array, dim=None):
        return np.max(array, axis=dim)

    @staticmethod
    def min(array, dim=None):
        return np.min(array, axis=dim)

    @staticmethod
    def norm(array, ord=None, dim=None):
        return np.linalg.norm(array, ord=ord, axis=dim)

    @staticmethod
    def diag(array):
        return np.diag(array)

    @staticmethod
    def diagonal(array):
        return np.diagonal(array)

    @staticmethod
    def cholesky(array):
        return np.linalg.cholesky(array)

    @staticmethod
    def inv(array):
        return np.linalg.inv(array)

    @staticmethod
    def maximum(x, y):
        return np.maximum(x, y)

    @staticmethod
    def minimum(x, y):
        return np.minimum(x, y)

    @staticmethod
    def logical_and(x, y):
        return np.logical_and(x, y)

    @classmethod
    def rand(cls, *dims, device=None):
        cls.check_device(device)
        return np.random.rand(*dims)

    @classmethod
    def randint(cls, low, high, size, device=None):
        assert isinstance(size, tuple)
        cls.check_device(device)
        return np.random.randint(low, high, size)

    @staticmethod
    def multinomial(p):
        if p.ndim == 1:
            return np.array([np.random.choice(len(p), p=p)])
        else:
            return np.array([[np.random.choice(p.shape[-1], p=p_i)] for p_i in p])

    @classmethod
    def uniform(cls, low, high, device=None):
        cls.check_device(device)
        return np.random.uniform(low, high)


class TorchBackend(ArrayBackend):
    """
    Array backend storing data in PyTorch ``Tensor`` objects. It supports GPU execution and is the backend of
    choice for neural-network based agents and vectorized environments running on device.

    """
    _DTYPE_MAP = {
        np.dtype('bool'):    torch.bool,
        np.dtype('uint8'):   torch.uint8,
        np.dtype('int8'):    torch.int8,
        np.dtype('int16'):   torch.int16,
        np.dtype('int32'):   torch.int32,
        np.dtype('int64'):   torch.int64,
        np.dtype('float16'): torch.float16,
        np.dtype('float32'): torch.float32,
        np.dtype('float64'): torch.float32,
    }

    @staticmethod
    def get_backend_name():
        return 'torch'

    @staticmethod
    def get_backend_serialization():
        return 'torch'

    @staticmethod
    def get_container_serialization():
        return 'torch'

    @classmethod
    def check_device(cls, device):
        return TorchUtils.get_device() if device is None else device

    @staticmethod
    def supports_devices():
        return True

    @staticmethod
    def get_device(array):
        return array.device

    @classmethod
    def same_device(cls, device_a, device_b):
        devices = [torch.device(cls.check_device(device)) for device in (device_a, device_b)]
        devices = [torch.device(device.type, torch.cuda.current_device())
                   if device.type == 'cuda' and device.index is None else device for device in devices]
        return devices[0] == devices[1]

    @staticmethod
    def convert_to_backend(backend, array, device=None):
        return backend.to_torch(array, device=device)

    @staticmethod
    def to_numpy(array):
        return None if array is None else array.detach().cpu().numpy()

    @classmethod
    def to_torch(cls, array, device=None):
        return None if array is None else array.to(cls.check_device(device))

    @staticmethod
    def to_list(array):
        return array.tolist()

    @classmethod
    def as_array(cls, array, device=None):
        return torch.as_tensor(array, device=cls.check_device(device))

    @classmethod
    def from_list(cls, array, device=None):
        if len(array) > 0 and isinstance(array[0], torch.Tensor):
            return torch.stack(array)
        else:
            return torch.tensor(array).to(cls.check_device(device))

    @classmethod
    def to_backend_dtype(cls, dtype):
        if isinstance(dtype, torch.dtype):
            return dtype
        return cls._DTYPE_MAP[np.dtype(dtype)]

    @classmethod
    def empty(cls, shape, device=None, dtype=None):
        device = cls.check_device(device)
        return torch.empty(shape, dtype=dtype, device=device)

    @classmethod
    def full(cls, shape, value, device=None):
        return torch.full(shape, value).to(device=cls.check_device(device))

    @classmethod
    def zeros(cls, *dims, dtype=torch.float32, device=None):
        device = cls.check_device(device)
        return torch.zeros(*dims, dtype=dtype, device=device)

    @classmethod
    def ones(cls, *dims, dtype=torch.float32, device=None):
        device = cls.check_device(device)
        return torch.ones(*dims, dtype=dtype, device=device)

    @classmethod
    def zeros_like(cls, array, dtype=torch.float32, device=None):
        device = array.device if device is None else device
        return torch.zeros_like(array, dtype=dtype, device=device)

    @classmethod
    def ones_like(cls, array, dtype=torch.float32, device=None):
        device = array.device if device is None else device
        return torch.ones_like(array, dtype=dtype, device=device)

    @classmethod
    def arange(cls, start, stop, step=1, dtype=None, device=None):
        device = cls.check_device(device)
        return torch.arange(start, stop, step, dtype=dtype, device=device)

    @classmethod
    def masked_init(cls, mask, values, device=None):
        device = cls.check_device(device)
        result = torch.empty((mask.shape[0],) + values.shape[1:], device=device)
        result[mask] = values
        return result

    @staticmethod
    def shape(array):
        return array.shape

    @staticmethod
    def size(arr):
        return torch.numel(arr)

    @staticmethod
    def none():
        return torch.nan

    @staticmethod
    def inf():
        return torch.inf

    @staticmethod
    def copy(array):
        return array.clone()

    @staticmethod
    def squeeze(array, dim=None):
        if dim is None:
            return torch.squeeze(array)
        else:
            return torch.squeeze(array, dim=dim)

    @staticmethod
    def expand_dims(array, dim):
        return torch.unsqueeze(array, dim=dim)

    @staticmethod
    def atleast_2d(array):
        return torch.atleast_2d(array)

    @staticmethod
    def repeat(array, repeats):
        return torch.repeat_interleave(array, repeats)

    @staticmethod
    def stack(lst, dim):
        return torch.stack(lst, dim=dim)

    @staticmethod
    def concatenate(list_of_arrays, dim=0):
        return torch.concat(list_of_arrays, dim=dim)

    @staticmethod
    def flatten(array):
        shape = array.shape
        new_shape = (shape[0]*shape[1], ) + shape[2:]
        return array.transpose(0, 1).reshape(new_shape)

    @staticmethod
    def pack_padded_sequence(array, mask):
        return array.transpose(0, 1)[mask.transpose(0, 1)]

    @staticmethod
    def masked_select(array, mask, size=None):
        if size is None:
            return array[mask]
        return array[TorchBackend.nonzero(mask, size=size)]

    @staticmethod
    def masked_assign(array, mask, values, size=None):
        if size is None:
            array[mask] = values
        else:
            array[TorchBackend.nonzero(mask, size=size)] = values

    @staticmethod
    def where(cond, x=None, y=None):
        assert (x is None) == (y is None), "Either both or neither of x and y should be given."
        if x is None:
            return torch.where(cond)
        else:
            return torch.where(cond, x, y)

    @staticmethod
    def nonzero(array, size=None):
        flat = array.flatten()
        indices = torch.nonzero(flat) if size is None else torch.nonzero_static(flat, size=size)
        return indices.squeeze(1)

    @staticmethod
    def abs(array):
        return torch.abs(array)

    @staticmethod
    def exp(array):
        return torch.exp(array)

    @staticmethod
    def sqrt(array):
        return torch.sqrt(array)

    @staticmethod
    def clip(array, min, max):
        return torch.clip(array, min, max)

    @staticmethod
    def sum(array, dim=None):
        return torch.sum(array, dim=dim)

    @staticmethod
    def cumsum(array, dim=0):
        return torch.cumsum(array, dim=dim)

    @staticmethod
    def searchsorted(sorted_array, values, side='left'):
        return torch.searchsorted(sorted_array, values, side=side)

    @staticmethod
    def median(array):
        return array.median()

    @staticmethod
    def argsort(array):
        return torch.argsort(array, stable=True)

    @staticmethod
    def max(array, dim=None):
        return torch.max(array) if dim is None else torch.max(array, dim=dim).values

    @staticmethod
    def min(array, dim=None):
        return torch.min(array) if dim is None else torch.min(array, dim=dim).values

    @staticmethod
    def norm(array, ord=None, dim=None):
        return torch.linalg.norm(array, ord=ord, dim=dim)

    @staticmethod
    def diag(array):
        return torch.diag(array)

    @staticmethod
    def diagonal(array):
        return torch.diagonal(array)

    @staticmethod
    def cholesky(array):
        return torch.linalg.cholesky(array)

    @staticmethod
    def inv(array):
        return torch.linalg.inv(array)

    @staticmethod
    def maximum(x, y):
        return torch.maximum(x, y)

    @staticmethod
    def minimum(x, y):
        return torch.minimum(x, y)

    @staticmethod
    def logical_and(x, y):
        return torch.logical_and(x, y)

    @classmethod
    def rand(cls, *dims, device=None):
        device = cls.check_device(device)
        return torch.rand(dims, device=device)

    @classmethod
    def randint(cls, low, high, size, device=None):
        device = cls.check_device(device)
        return torch.randint(low, high, size, device=device)

    @staticmethod
    def multinomial(p):
        return torch.multinomial(p, 1)

    @classmethod
    def uniform(cls, low, high, device=None):
        device = cls.check_device(device)
        low = torch.as_tensor(low, device=device)
        high = torch.as_tensor(high, device=device)
        return low + (high - low) * torch.rand_like(low)


class ListBackend(ArrayBackend):
    """
    Storage backend that keeps data in plain Python lists. It grows without pre-allocation (which allows
    collecting episodes of unbounded/infinite horizon) and can hold ragged or non-array observations and
    actions. It is numpy-serialized: container reshaping (``empty``, ``full``, ``concatenate``, ``flatten``,
    ``pack_padded_sequence``) is list-native and ragged-safe, while any numeric computation materializes the
    (regular) data to numpy via ``as_array``.

    """
    @staticmethod
    def get_backend_name():
        return 'list'

    @staticmethod
    def get_backend_serialization():
        return 'numpy'

    @staticmethod
    def get_container_serialization():
        return 'pickle'

    @classmethod
    def convert_to_backend(cls, backend, array, device=None):
        cls.check_device(device)
        return array

    @classmethod
    def convert_to_backend_mask(cls, backend, mask, device=None):
        return NumpyBackend.convert_to_backend(backend, mask, device)

    @staticmethod
    def to_numpy(array):
        return np.array(array)

    @classmethod
    def to_torch(cls, array, device=None):
        return None if array is None else NumpyBackend.to_torch(cls.to_numpy(array), device=device)

    @staticmethod
    def to_list(array):
        return array

    @classmethod
    def as_array(cls, array, device=None):
        cls.check_device(device)
        return np.array(array)

    @classmethod
    def from_list(cls, array, device=None):
        cls.check_device(device)
        return array

    @staticmethod
    def to_backend_dtype(dtype):
        return dtype

    @staticmethod
    def empty(shape, device=None, dtype=None):
        if len(shape) == 0:
            return None
        return [ListBackend.empty(shape[1:]) for _ in range(shape[0])]

    @classmethod
    def full(cls, shape, value, device=None):
        cls.check_device(device)
        if len(shape) == 0:
            return value
        return [ListBackend.full(shape[1:], value) for _ in range(shape[0])]

    @classmethod
    def zeros(cls, *dims, dtype=float, device=None):
        cls.check_device(device)
        return NumpyBackend.zeros(*dims, dtype=dtype)

    @classmethod
    def ones(cls, *dims, dtype=float, device=None):
        cls.check_device(device)
        return NumpyBackend.ones(*dims, dtype=dtype)

    @classmethod
    def zeros_like(cls, array, dtype=float, device=None):
        cls.check_device(device)
        return NumpyBackend.zeros_like(array, dtype=dtype)

    @classmethod
    def ones_like(cls, array, dtype=float, device=None):
        cls.check_device(device)
        return NumpyBackend.ones_like(array, dtype=dtype)

    @classmethod
    def arange(cls, start, stop, step=1, dtype=None, device=None):
        cls.check_device(device)
        return NumpyBackend.arange(start, stop, step, dtype=dtype)

    @classmethod
    def masked_init(cls, mask, values, device=None):
        cls.check_device(device)
        result = [None] * len(mask)
        for j, i in enumerate(NumpyBackend.nonzero(mask)):
            result[int(i)] = copy.deepcopy(values[j])
        return result

    @staticmethod
    def shape(array):
        return NumpyBackend.shape(NumpyBackend.as_array(array))

    @staticmethod
    def size(arr):
        return NumpyBackend.size(arr)

    @staticmethod
    def none():
        return None

    @staticmethod
    def inf():
        return NumpyBackend.inf()

    @staticmethod
    def copy(array):
        return copy.deepcopy(array)

    @staticmethod
    def squeeze(array, dim=None):
        return NumpyBackend.squeeze(array, dim)

    @staticmethod
    def expand_dims(array, dim):
        return NumpyBackend.expand_dims(array, dim)

    @staticmethod
    def atleast_2d(array):
        return NumpyBackend.atleast_2d(array)

    @staticmethod
    def repeat(array, repeats):
        return NumpyBackend.repeat(array, repeats)

    @staticmethod
    def stack(lst, dim):
        return NumpyBackend.stack(lst, dim)

    @classmethod
    def concatenate(cls, list_of_arrays, dim=0):
        if dim != 0:
            return NumpyBackend.concatenate([cls.as_array(array) for array in list_of_arrays], dim)
        result = []
        for array in list_of_arrays:
            result += list(array)
        return result

    @classmethod
    def concatenate_arrays(cls, list_of_arrays, dim=0):
        return NumpyBackend.concatenate(list_of_arrays, dim)

    @staticmethod
    def flatten(array):
        n_steps = len(array)
        n_envs = len(array[0])
        return [array[s][e] for e in range(n_envs) for s in range(n_steps)]

    @staticmethod
    def pack_padded_sequence(array, mask):
        n_steps = len(array)
        n_envs = mask.shape[1]
        return [array[s][e] for e in range(n_envs) for s in range(n_steps) if mask[s, e]]

    @staticmethod
    def masked_select(array, mask, size=None):
        return [array[int(i)] for i in NumpyBackend.nonzero(mask)]

    @staticmethod
    def masked_assign(array, mask, values, size=None):
        for j, i in enumerate(NumpyBackend.nonzero(mask)):
            array[int(i)] = copy.deepcopy(values[j])

    @staticmethod
    def where(cond, x=None, y=None):
        return NumpyBackend.where(cond, x, y)

    @staticmethod
    def nonzero(array, size=None):
        return NumpyBackend.nonzero(array)

    @staticmethod
    def abs(array):
        return NumpyBackend.abs(array)

    @staticmethod
    def exp(array):
        return NumpyBackend.exp(array)

    @staticmethod
    def sqrt(array):
        return NumpyBackend.sqrt(array)

    @staticmethod
    def clip(array, min, max):
        return NumpyBackend.clip(array, min, max)

    @staticmethod
    def sum(array, dim=None):
        return NumpyBackend.sum(array, dim)

    @staticmethod
    def cumsum(array, dim=0):
        return NumpyBackend.cumsum(array, dim)

    @staticmethod
    def searchsorted(sorted_array, values, side='left'):
        return NumpyBackend.searchsorted(sorted_array, values, side)

    @staticmethod
    def median(array):
        return NumpyBackend.median(array)

    @staticmethod
    def argsort(array):
        return NumpyBackend.argsort(array)

    @staticmethod
    def max(array, dim=None):
        return NumpyBackend.max(array, dim)

    @staticmethod
    def min(array, dim=None):
        return NumpyBackend.min(array, dim)

    @staticmethod
    def norm(array, ord=None, dim=None):
        return NumpyBackend.norm(array, ord=ord, dim=dim)

    @staticmethod
    def diag(array):
        return NumpyBackend.diag(array)

    @staticmethod
    def diagonal(array):
        return NumpyBackend.diagonal(array)

    @staticmethod
    def cholesky(array):
        return NumpyBackend.cholesky(array)

    @staticmethod
    def inv(array):
        return NumpyBackend.inv(array)

    @staticmethod
    def maximum(x, y):
        return NumpyBackend.maximum(x, y)

    @staticmethod
    def minimum(x, y):
        return NumpyBackend.minimum(x, y)

    @staticmethod
    def logical_and(x, y):
        return NumpyBackend.logical_and(x, y)

    @classmethod
    def rand(cls, *dims, device=None):
        cls.check_device(device)
        return NumpyBackend.rand(*dims)

    @classmethod
    def randint(cls, low, high, size, device=None):
        cls.check_device(device)
        return NumpyBackend.randint(low, high, size)

    @staticmethod
    def multinomial(p):
        return NumpyBackend.multinomial(np.asarray(p))

    @classmethod
    def uniform(cls, low, high, device=None):
        cls.check_device(device)
        return NumpyBackend.uniform(low, high)
