"""Chunked frame evaluation must reproduce the all-frames vmap exactly."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from dmff.mbar import buildInputEnergyFunction, _resolve_batch_size


def _lj(pos, box, pairs, params):
    d = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    d = d - box.diagonal() * jnp.round(d / box.diagonal())
    r2 = jnp.sum(d * d, axis=1)
    sr6 = (params["sigma"] ** 2 / r2) ** 3
    return jnp.sum(4.0 * params["epsilon"] * (sr6 * sr6 - sr6) * pairs[:, 2])


def _inputs(n_frames=23, n_atoms=30, seed=0):
    rng = np.random.default_rng(seed)
    pos = jnp.array(rng.uniform(0, 2.0, (n_frames, n_atoms, 3)))
    box = jnp.array(np.broadcast_to(np.eye(3) * 2.0, (n_frames, 3, 3)).copy())
    ia, ib = np.triu_indices(n_atoms, k=1)
    pr = np.stack([ia, ib, np.ones_like(ia)], axis=1)
    pairs = jnp.array(np.broadcast_to(pr, (n_frames,) + pr.shape).copy())
    vol = jnp.full((n_frames,), 8.0)
    return pos, box, pairs, vol


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
@pytest.mark.parametrize("batch_size", [1, 5, 7, 23, 100])
def test_batched_matches_vmap(ensemble, batch_size):
    inputs = _inputs()
    params = {"sigma": jnp.array(0.3), "epsilon": jnp.array(0.5)}
    ref = buildInputEnergyFunction(_lj, ensemble=ensemble, batch_size=None)
    bat = buildInputEnergyFunction(_lj, ensemble=ensemble, batch_size=batch_size)
    np.testing.assert_allclose(bat(*inputs, params), ref(*inputs, params), rtol=1e-12)

    def obj(f):
        return lambda p: jnp.sum(jnp.exp(-1e-3 * f(*inputs, p)))

    g_ref = jax.grad(obj(ref))(params)
    g_bat = jax.grad(obj(bat))(params)
    for k in params:
        np.testing.assert_allclose(g_bat[k], g_ref[k], rtol=1e-10)


def test_env_fallback(monkeypatch):
    monkeypatch.delenv("DMFF_ENERGY_BATCH_SIZE", raising=False)
    assert _resolve_batch_size(None) is None
    monkeypatch.setenv("DMFF_ENERGY_BATCH_SIZE", "50")
    assert _resolve_batch_size(None) == 50
    assert _resolve_batch_size(8) == 8
    monkeypatch.setenv("DMFF_ENERGY_BATCH_SIZE", "0")
    assert _resolve_batch_size(None) is None


def test_traj_inputs_are_float64():
    """1-12: mdtraj's float32 xyz / box / volume reach the potential as float64."""
    import mdtraj as md
    from dmff.mbar import buildTrajEnergyFunction

    pos, box, _, _ = _inputs(n_frames=4, n_atoms=6)
    top = md.Topology()
    chain = top.add_chain()
    for _ in range(6):
        top.add_atom("Ar", md.element.argon, top.add_residue("AR", chain))
    traj = md.Trajectory(np.asarray(pos, dtype=np.float32), top,
                         unitcell_lengths=np.full((4, 3), 2.0, dtype=np.float32),
                         unitcell_angles=np.full((4, 3), 90.0, dtype=np.float32))
    assert traj.xyz.dtype == np.float32
    params = {"sigma": jnp.array(0.3), "epsilon": jnp.array(0.5)}
    efunc = buildTrajEnergyFunction(_lj, np.ones((6, 6), dtype=int), 1.0, usePBC=False,
                                    ensemble="npt")
    ener, pos_list, box_list, _, vol_list = efunc(traj, params, return_input=True)
    for a in (pos_list, box_list, vol_list, ener):
        assert a.dtype == jnp.float64
    np.testing.assert_array_equal(pos_list, traj.xyz.astype(np.float64))
    np.testing.assert_array_equal(box_list, traj.unitcell_vectors.astype(np.float64))
