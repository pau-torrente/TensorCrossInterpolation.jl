"""Tensor contraction helpers for JAX-based tensor cross interpolation."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp


def contract_tensor_train(cores: Sequence[jax.Array]) -> jax.Array:
    """Return the full tensor resulting from contracting the provided cores."""
    raise NotImplementedError


def contract_with_vector(core: jax.Array, vector: jax.Array, *, axis: int) -> jax.Array:
    """Contract a tensor train core with a vector along the specified axis."""
    raise NotImplementedError
