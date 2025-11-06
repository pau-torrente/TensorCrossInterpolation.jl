"""Abstract base classes for matrix cross interpolation using JAX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple

import jax
import jax.numpy as jnp


class MatrixEvaluator(Protocol):
    """Protocol for eager-mode evaluation of matrix entries."""

    def __call__(self, row: int, col: int) -> jax.Array:
        """Return the matrix entry located at ``(row, col)``."""
        ...


@dataclass
class AbstractMatrixCrossInterpolator:
    """Base dataclass describing a cross interpolation view of a matrix."""

    shape: Tuple[int, int]
    dtype: jnp.dtype

    def evaluate(self, row: int, col: int) -> jax.Array:
        """Return the interpolated value at the specified position."""
        raise NotImplementedError

    def submatrix(self, rows: Sequence[int], cols: Sequence[int]) -> jax.Array:
        """Return a dense eager submatrix for the provided indices."""
        raise NotImplementedError

    def rank(self) -> int:
        """Return the numerical rank tracked by the interpolator."""
        raise NotImplementedError

    def available_rows(self) -> Sequence[int]:
        """Return the set of row indices currently accessible for pivoting."""
        raise NotImplementedError

    def available_cols(self) -> Sequence[int]:
        """Return the set of column indices currently accessible for pivoting."""
        raise NotImplementedError
