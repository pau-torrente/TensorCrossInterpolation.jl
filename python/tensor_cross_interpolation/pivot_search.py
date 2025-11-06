"""Global pivot search interfaces for eager-mode JAX implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

import jax
import jax.numpy as jnp

from .matrix_ci import PivotSelection


class PivotSearchStrategy(Protocol):
    """Protocol describing a strategy for selecting new pivots."""

    def propose(self, errors: jax.Array, candidates: Sequence[PivotSelection]) -> PivotSelection:
        """Choose the next pivot based on eager-mode error evaluations."""
        ...


@dataclass
class MaxErrorPivotSearch:
    """Placeholder strategy that selects the pivot with maximal error."""

    def propose(self, errors: jax.Array, candidates: Sequence[PivotSelection]) -> PivotSelection:
        """Return the candidate pivot associated with the largest error."""
        raise NotImplementedError
