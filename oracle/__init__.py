"""ORACLE - a local, multi-strategy reasoning engine."""
from .core import Oracle, Answer

__all__ = ["Oracle", "Answer"]
try:  # written by the release build (packaging/oracle.spec)
    from ._release import VERSION as __version__
except ImportError:
    __version__ = "0.0.0+source"
