"""Error types raised by EvoQuant.

    EvoQuantError
      InputError         also a ValueError           unusable input to a checked function
      SolverError        also a RuntimeError         a solver failed
        ConvergenceError                             it stopped before reaching its tolerance
      NumericalError     also a FloatingPointError   a result overflowed or is not finite
      ProviderError      also a RuntimeError         a data download or its response failed

Each type is also a standard Python error, so ``except RuntimeError`` still works.
Most functions report a bad argument with a plain ``ValueError``.
"""

__all__ = ["EvoQuantError", "InputError", "SolverError", "ConvergenceError",
           "NumericalError", "ProviderError"]


class EvoQuantError(Exception):
    """Base class of the errors defined by the library."""


class InputError(EvoQuantError, ValueError):
    """The input is missing values or has the wrong shape, sign or range."""


class SolverError(EvoQuantError, RuntimeError):
    """A numerical solver did not return a usable answer."""


class ConvergenceError(SolverError):
    """A solver stopped before it reached its tolerance."""


class NumericalError(EvoQuantError, FloatingPointError):
    """A calculation overflowed or produced a value that is not finite."""


class ProviderError(EvoQuantError, RuntimeError):
    """Provider request or response failure with credentials redacted."""
