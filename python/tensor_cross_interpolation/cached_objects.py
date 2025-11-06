"""Cached function and tensor train helpers for eager-mode JAX workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import jax
import jax.numpy as jnp

from .tensor_trains import TensorTrain


@dataclass
class CachedFunction:
    """Placeholder container caching evaluations of a callable on eager tensors."""

    fn: Callable[..., jax.Array]
    cache: Dict[Sequence[int], jax.Array]

    def evaluate(self, *indices: int) -> jax.Array:
        """Return a cached value or perform a new eager evaluation."""
        raise NotImplementedError


@dataclass
class CachedTensorTrain(TensorTrain):
    """Tensor train wrapper that caches intermediate contractions."""

    def cached_contract(self, indices: Sequence[int]) -> jax.Array:
        """Return a cached contraction result for the provided indices."""
        raise NotImplementedError
