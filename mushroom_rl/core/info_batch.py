from collections.abc import Mapping


class InfoBatch(Mapping):
    """
    Read-only mapping from every key of a batch of reported information to the array of its values, along with the
    mask of the entries that were reported. The entries that were not reported are unspecified.

    """
    def __init__(self, values, masks):
        """
        Constructor.

        Args:
            values (dict): the array of the values of every key;
            masks (dict): the boolean array of the reported entries of every key that was not reported in every
                entry, shaped like the leading axes of its values.

        """
        self._values = values
        self._masks = masks

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    @property
    def mask(self):
        """
        Returns:
            A flat dictionary holding, for every key that was not reported in every entry, a boolean array shaped
            like the leading axes of its values, ``True`` where the entry was reported. A key that is not in it was
            reported in every entry.

        """
        return self._masks
