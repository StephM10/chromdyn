"""Unified CPU/CuPy array backend resolution for chromdyn analysis modules."""

import logging
import warnings
from typing import Any, Optional, Tuple

import numpy as np

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

VALID_ARRAY_BACKENDS = frozenset({"auto", "cpu", "gpu", "cuda"})


def is_cupy_cuda_available(
    *,
    cupy_available: bool = CUPY_AVAILABLE,
    cupy_module: Any = cp,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Return True if CuPy is available and at least one CUDA device is accessible."""
    if not cupy_available or cupy_module is None:
        return False
    try:
        return bool(cupy_module.cuda.runtime.getDeviceCount() > 0)
    except Exception as exc:
        if logger is not None:
            logger.warning("CUDA runtime unavailable: %s", exc)
        return False


def resolve_array_backend(
    backend: str = "auto",
    *,
    cupy_available: bool = CUPY_AVAILABLE,
    cupy_module: Any = cp,
    logger: Optional[logging.Logger] = None,
    warn_on_fallback: bool = True,
) -> Tuple[bool, Any]:
    """Resolve an analysis backend name to ``(use_gpu, array_module)``.

    Accepts ``'auto'``, ``'cpu'``, ``'gpu'``, or ``'cuda'`` (case-insensitive).
    Raises ``ValueError`` for unsupported values. Falls back to NumPy CPU when
    CuPy or a CUDA device is unavailable.
    """
    if not isinstance(backend, str):
        raise ValueError("Backend must be one of 'auto', 'cpu', 'gpu', or 'cuda'.")
    normalized = backend.strip().lower()
    if normalized not in VALID_ARRAY_BACKENDS:
        raise ValueError("Backend must be one of 'auto', 'cpu', 'gpu', or 'cuda'.")

    if normalized == "cpu":
        return False, np

    available = is_cupy_cuda_available(
        cupy_available=cupy_available,
        cupy_module=cupy_module,
        logger=logger,
    )
    if available:
        return True, cupy_module

    if normalized in {"gpu", "cuda"}:
        message = (
            f"{backend!r} requested, but CuPy/CUDA device is unavailable. "
            "Falling back to CPU."
        )
        if logger is not None:
            logger.warning(message)
        if warn_on_fallback:
            warnings.warn(message, UserWarning, stacklevel=3)

    return False, np


def free_cupy_memory_pool(
    *,
    cupy_available: bool = CUPY_AVAILABLE,
    cupy_module: Any = cp,
) -> None:
    """Release cached CuPy device blocks when a CuPy memory pool is present."""
    if (
        cupy_available
        and cupy_module is not None
        and hasattr(cupy_module, "get_default_memory_pool")
    ):
        cupy_module.get_default_memory_pool().free_all_blocks()
