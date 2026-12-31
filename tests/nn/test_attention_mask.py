"""Attention masks exclude hidden keys for any finite valid score while keeping empty rows uniform."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from hyperbolix.nn.hyperboloid_attention import HyperboloidFullAttention
from hyperbolix.nn.hyperboloid_core import _mask_scores, spatial_to_hyperboloid


def test_causal_mask_with_extreme_valid_score():
    m = HyperboloidFullAttention(in_dim=3, out_dim=3, num_heads=2, init_tau=1.0, rngs=nnx.Rngs(13))
    q = spatial_to_hyperboloid(jnp.full((1, 2, 2, 2), 1e10, dtype=jnp.float32), 1.0)
    k = q.at[:, 0, :, 1:].multiply(-1.0)
    w = m._attention_weights(q, k, 1.0, True)
    np.testing.assert_array_equal(w[0, 0, :, 1], 0.0)
    np.testing.assert_array_equal(w[0, 0, :, 0], 1.0)


def test_mask_scores_fills_nonempty_with_neg_inf_and_empty_rows_uniform():
    scores = jnp.array([[0.5, -2.0, 1.0], [0.0, 1.0, 2.0], [-8e20, 3.0, 4.0]], dtype=jnp.float32)
    valid = jnp.array([[True, True, False], [False, False, False], [True, False, False]])
    out = _mask_scores(scores, valid)
    np.testing.assert_array_equal(np.asarray(out[0]), np.array([0.5, -2.0, -np.inf], dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(out[1]), np.zeros(3, dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(out[2]), np.array([-8e20, -np.inf, -np.inf], dtype=jnp.float32))

    weights = jax.nn.softmax(out, axis=-1)
    np.testing.assert_allclose(np.asarray(weights[1]), np.full(3, 1.0 / 3.0, dtype=jnp.float32), rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(weights[2]), np.array([1.0, 0.0, 0.0], dtype=jnp.float32))

    # Gradients stay finite on both normal, empty and extreme rows, and are zero on masked entries.
    grad = jax.grad(lambda s: jnp.sum(jax.nn.softmax(_mask_scores(s, valid), axis=-1) * jnp.array([1.0, 2.0, 3.0])))(scores)
    assert bool(jnp.all(jnp.isfinite(grad)))
    np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(valid)], 0.0)

    # allow_empty_rows=False agrees on every non-empty row.
    np.testing.assert_array_equal(
        np.asarray(_mask_scores(scores[::2], valid[::2], allow_empty_rows=False)),
        np.asarray(out[::2]),
    )
