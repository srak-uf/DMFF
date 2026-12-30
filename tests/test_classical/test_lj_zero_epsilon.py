import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from dmff.classical.inter import (
    LennardJonesForce,
    LennardJonesLongRangeForce,
    LennardJonesPMEForce,
)

N_ATOMS = 27
TYPES = np.arange(N_ATOMS) % 3
NBFIX = np.zeros((0, 3), dtype=int)


def _energy(method):
    """The energy as a function of the epsilons and sigmas of three types."""
    grid = np.array(list(np.ndindex(3, 3, 3))) * 0.8 + 0.2
    positions = jnp.array(grid + np.random.default_rng(0).uniform(-0.1, 0.1, grid.shape))
    box = jnp.eye(3) * 2.4
    fix = jnp.zeros((0, 3))
    if method == "dispersion correction":
        counts = np.triu(np.full((3, 3), 81))
        np.fill_diagonal(counts, 36)
        force = LennardJonesLongRangeForce(1.0, TYPES, NBFIX, counts).generate_get_energy()
        return lambda eps, sig: force(box, eps, sig, fix, fix)
    if method == "LJPME":
        force = LennardJonesPMEForce(1.0, TYPES, NBFIX, 4.0, (32, 32, 32)).generate_get_energy()
    else:
        force = LennardJonesForce(0.0, 1.0, TYPES, NBFIX).generate_get_energy()
    pairs = jnp.array([[i, j, 4] for i in range(N_ATOMS) for j in range(i + 1, N_ATOMS)])
    mscales = jnp.ones(6)
    return lambda eps, sig: force(positions, box, pairs, eps, sig, fix, fix, mscales)


@pytest.mark.parametrize("sigma", [0.1, 0.0])
@pytest.mark.parametrize("method", ["cutoff", "LJPME", "dispersion correction"])
def test_gradients_with_a_zero_epsilon(method, sigma):
    energy = jax.jit(jax.value_and_grad(_energy(method), argnums=(0, 1)))
    sig = jnp.array([0.3, 0.25, sigma])
    value, grads = energy(jnp.array([0.3, 0.2, 0.0]), sig)
    # the limit for the other two types
    expected, limit = energy(jnp.array([0.3, 0.2, 1e-12]), jnp.array([0.3, 0.25, 0.1]))
    npt.assert_allclose(value, expected, rtol=1e-4)
    for grad, other in zip(grads, limit):
        assert jnp.isfinite(other).all()
        npt.assert_allclose(grad[:2], other[:2], rtol=1e-3)
        assert grad[2] == 0.0


@pytest.mark.parametrize("method", ["cutoff", "LJPME", "dispersion correction"])
def test_gradients_do_not_depend_on_the_scale_of_epsilon(method):
    gradient = jax.jit(jax.grad(_energy(method)))
    eps, sig = jnp.array([0.3, 0.2, 0.1]), jnp.array([0.3, 0.25, 0.1])
    # the product of two such epsilons is below the smallest number
    small = eps * (jnp.finfo(eps.dtype).tiny * 1e10)
    npt.assert_allclose(gradient(small, sig), gradient(eps, sig), rtol=1e-3)


def test_a_negative_epsilon_is_not_hidden():
    energy = _energy("LJPME")(jnp.array([0.3, 0.2, -0.1]), jnp.array([0.3, 0.25, 0.1]))
    assert jnp.isnan(energy)
