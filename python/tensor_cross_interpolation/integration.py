"""Numerical integration helpers for JAX-based tensor cross interpolation."""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp

from .tensor_trains import TensorTrain


def integrate_tensor_train(train: TensorTrain, *, axis: int) -> jax.Array:
    """Integrate a tensor train along the specified axis in eager mode."""
    raise NotImplementedError


def integrate_function_over_train(train: TensorTrain, fn: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """Integrate a callable over the domain represented by the tensor train."""
    raise NotImplementedError
