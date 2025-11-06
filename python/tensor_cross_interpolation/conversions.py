"""Conversion helpers bridging between dense tensors and cross interpolation models."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp

from .tensor_trains import TensorTrain


def tensor_train_from_dense(tensor: jax.Array, max_rank: int) -> TensorTrain:
    """Construct a tensor train approximation from a dense tensor."""
    raise NotImplementedError


def dense_from_tensor_train(train: TensorTrain) -> jax.Array:
    """Materialize a dense tensor from the provided tensor train."""
    raise NotImplementedError
