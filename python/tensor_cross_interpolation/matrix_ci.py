"""Concrete structures modeling matrix cross interpolation workflows in JAX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

from .abstract_matrix_ci import AbstractMatrixCrossInterpolator, MatrixEvaluator
from .sweep_strategies import SweepStrategy


@dataclass
class PivotSelection:
    """Dataclass representing a candidate pivot location."""

    row: int
    col: int


@dataclass
class MatrixCrossInterpolator(AbstractMatrixCrossInterpolator):
    """Concrete placeholder for eager-mode matrix cross interpolation using JAX."""

    evaluator: MatrixEvaluator
    pivot_strategy: SweepStrategy
    max_rank: Optional[int] = None

    def update(self, pivot: PivotSelection) -> None:
        """Update the interpolator state using the provided pivot."""
        raise NotImplementedError

    def compute_local_error(self, reference: jax.Array, rows: Sequence[int], cols: Sequence[int]) -> jax.Array:
        """Return the local interpolation error over the provided submatrix."""
        raise NotImplementedError

    def find_new_pivot(self, reference: jax.Array) -> Tuple[PivotSelection, jax.Array]:
        """Return the next pivot and its associated error magnitude."""
        raise NotImplementedError
