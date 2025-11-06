"""Sweep strategy abstractions for tensor cross interpolation in JAX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

import jax
import jax.numpy as jnp


class SweepState(Protocol):
    """Protocol describing mutable sweep state for a cross interpolation sweep."""

    def current_index(self) -> int:
        """Return the current position of the sweep."""
        ...


class SweepStrategy(Protocol):
    """Protocol for strategy objects controlling tensor cross interpolation sweeps."""

    def initialize(self, rank: int, dimension: int) -> SweepState:
        """Return an initial sweep state for the provided configuration."""
        ...

    def step(self, state: SweepState) -> SweepState:
        """Advance the sweep state to the next location."""
        ...


@dataclass
class LeftToRightSweep:
    """Placeholder dataclass modeling a left-to-right sweep strategy."""

    dimension: int

    def build(self) -> SweepStrategy:
        """Return a sweep strategy configured for left-to-right traversal."""
        raise NotImplementedError
