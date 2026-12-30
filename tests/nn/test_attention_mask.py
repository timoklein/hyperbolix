"""A causal mask excludes hidden keys also when every valid score is below the finite mask fill."""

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


def test_mask_scores_keeps_finite_fill_and_uniform_empty_rows():
    scores = jnp.array([[0.5, -2.0, 1.0], [0.0, 1.0, 2.0], [-8e20, 3.0, 4.0]], dtype=jnp.float32)
    valid = jnp.array([[True, True, False], [False, False, False], [True, False, False]])
    out = np.asarray(_mask_scores(scores, valid, -1e18))
    np.testing.assert_array_equal(out[0], np.array([0.5, -2.0, -1e18], dtype=np.float32))
    np.testing.assert_array_equal(out[1], np.full(3, -1e18, dtype=np.float32))
    np.testing.assert_array_equal(out[2], np.array([-8e20, -np.inf, -np.inf], dtype=np.float32))
