"""Global search utilities for selecting pivot candidates in JAX."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import jax
import jax.numpy as jnp

from .matrix_ci import PivotSelection


def search_for_pivots(evaluator: Callable[[int, int], jax.Array], rows: Sequence[int], cols: Sequence[int]) -> Tuple[PivotSelection, jax.Array]:
    """Return a pivot candidate discovered via global search heuristics."""
    raise NotImplementedError
