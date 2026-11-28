"""Exception hierarchy.

Every error the package raises on purpose derives from :class:`EpsCISError`, so the applications
(CLI, GUI) report it as a one-line message and only genuine bugs surface as tracebacks.
"""


class EpsCISError(Exception):
    """Base class of all deliberate errors of the package."""


class ConfigError(EpsCISError, ValueError):
    """A configuration is invalid: an unknown key, a value out of range, a bad file."""


class DatasetError(EpsCISError, ValueError):
    """A dataset cannot be loaded, does not match its schema or has no usable target."""


class RegistryError(EpsCISError, LookupError):
    """A plug-in name is unknown or registered twice."""


class AlgorithmUndefinedError(EpsCISError, RuntimeError):
    """ε-CIS is undefined for the given data and parameters.

    Examples: ε = (min y + max y)/k is not positive (min y + max y ≤ 0), the range formula meets a
    constant target, or the sample has fewer than two objects.
    """
