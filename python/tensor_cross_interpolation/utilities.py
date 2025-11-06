"""Utility interfaces for tensor cross interpolation in JAX."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol, Sequence, Tuple

import jax
import jax.numpy as jnp


class RandomKeyGenerator(Protocol):
    """Protocol describing a callable that returns a new JAX PRNGKey."""

    def __call__(self, key: jax.Array) -> jax.Array:
        """Return a new random key derived from the input key."""
        ...


def initialize_random_key(seed: int) -> jax.Array:
    """Create an initial PRNG key for eager-mode JAX workflows."""
    raise NotImplementedError


def ensure_eager_execution() -> None:
    """Validate that eager execution is enabled for the current JAX session."""
    raise NotImplementedError


class LinearAlgebraBackend(Protocol):
    """Protocol describing linear algebra helpers for eager JAX tensors."""

    def qr(self, matrix: jax.Array, *, mode: str = "reduced") -> Tuple[jax.Array, jax.Array]:
        """Return an eager-mode QR factorization of the provided matrix."""
        ...

    def svd(self, matrix: jax.Array, *, full_matrices: bool = False) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return an eager-mode SVD factorization of the provided matrix."""
        ...
