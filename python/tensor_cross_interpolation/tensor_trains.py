"""Tensor train data structures for JAX-based tensor cross interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Protocol, Sequence

import jax
import jax.numpy as jnp


class TensorTrainSite(Protocol):
    """Protocol representing an individual site tensor in a tensor train."""

    def shape(self) -> Sequence[int]:
        """Return the shape of the site tensor."""
        ...


@dataclass
class TensorTrain:
    """Placeholder tensor-train container for eager-mode JAX arrays."""

    cores: Sequence[jax.Array]

    def sitedims(self) -> Sequence[int]:
        """Return the physical dimensions of each tensor train site."""
        raise NotImplementedError

    def ranks(self) -> Sequence[int]:
        """Return the ranks associated with the tensor train decomposition."""
        raise NotImplementedError

    def evaluate(self, indices: Sequence[int]) -> jax.Array:
        """Return the eager evaluation of the tensor train at the provided indices."""
        raise NotImplementedError


def tensor_train(cores: Sequence[jax.Array]) -> TensorTrain:
    """Construct a tensor train wrapper around eager JAX tensor cores."""
    raise NotImplementedError
