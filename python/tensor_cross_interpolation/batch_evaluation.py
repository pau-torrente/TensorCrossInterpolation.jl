"""Batch evaluation utilities for tensor cross interpolation in JAX."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp

from .tensor_trains import TensorTrain


def batched_evaluate(train: TensorTrain, indices: jax.Array) -> jax.Array:
    """Evaluate a tensor train at a batch of multi-indices in eager mode."""
    raise NotImplementedError
