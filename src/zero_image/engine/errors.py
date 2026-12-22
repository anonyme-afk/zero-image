"""Exception hierarchy for ZERO-IMAGE."""

from __future__ import annotations


class ZeroImageError(Exception):
    """Base class for all ZERO-IMAGE errors."""


class ConfigError(ZeroImageError, ValueError):
    """Raised when generation parameters are invalid or unsupported."""


class EngineError(ZeroImageError, RuntimeError):
    """Raised when the engine fails to produce an image."""


class JobCancelledError(ZeroImageError):
    """Raised inside a worker when its job has been cancelled."""


class JobNotFoundError(ZeroImageError, KeyError):
    """Raised when a job id is unknown."""


class AssetNotFoundError(ZeroImageError, FileNotFoundError):
    """Raised when an asset id cannot be resolved."""


class PathSecurityError(ZeroImageError, PermissionError):
    """Raised when a path escapes the configured asset root."""
