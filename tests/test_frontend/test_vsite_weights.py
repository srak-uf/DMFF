"""Virtual-site weights passed through the paramset must reach the right sites.

``DMFFTopology.buildVSiteUpdateFunction`` stores one weight per XML virtual-site
definition (``xmlidx``) in ``paramset["VirtualSite"]``.  ``update_func(pos, params)``
has to hand every site the weight of its own definition, whatever the order and
number of molecule kinds in the topology.

Test system (tests/data/vsite_mix_sl_bf4.xml, vsite_mix_*.pdb): 2 sulfolane (SL,
two average2 sites on the O axis, w2 = -0.25) and 2 BF4- (six average2 sites at the
F-F edge midpoints, w2 = 0.5), stacked as "SL SL BF4 BF4" (block),
"SL BF4 SL BF4" (alternating) or "BF4 SL SL BF4" (irregular).  A strict alternation
repeats with the period of the per-definition list, so the site positions there
come out right even with a periodic assignment; its gradients and the other two
orders do not.  Coordinates are taken from
02_SLLi_crystal/Madrid/.../initial_453.15_topo.pdb.  All lengths are in nm.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from dmff import Hamiltonian
from dmff.api.paramset import ParamSet
from dmff.api.topology import DMFFTopology
from dmff.api.vsite import VirtualSite
from dmff.api.vstools import insertVirtualSites

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
XML = os.path.join(DATA, "vsite_mix_sl_bf4.xml")
# DMFF_batch feeds float32 trajectory positions to the potential
POS_DTYPE = np.float32
ATOL_NM = 1e-5
GRAD_RTOL = 1e-2


def _openmm_vsite_positions(pdb):
    """VS positions from OpenMM, per residue: list of (n_vs_in_residue, 3) arrays in nm."""
    ff = app.ForceField(XML)
    modeller = app.Modeller(pdb.topology, pdb.getPositions())
    modeller.addExtraParticles(ff)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(modeller.getPositions())
    ctx.computeVirtualSites()
    xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    return [np.asarray(xyz)[[a.index for a in r.atoms() if system.isVirtualSite(a.index)]]
            for r in modeller.topology.residues()]


def _dmff_setup(pdb):
    """DMFF potential, VS parameters and positions (n_atoms_with_vs, 3) with VS slots at 0."""
    ham = Hamiltonian(XML)
    pots = ham.createPotential(pdb.topology, nonbondedMethod=app.NoCutoff)
    top = pots.topology
    vs_idx = {v.vatom.index for v in top.vsites()}
    real = [a.index for a in top.atoms() if a.index not in vs_idx]
    xyz = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    pos = np.zeros((top.getNumAtoms(), 3), dtype=POS_DTYPE)
    pos[real] = xyz
    return pots, ham.paramset.parameters["VirtualSite"], jnp.asarray(pos)


def _assert_same_sites(top, pos, ref_per_residue):
    """Each residue's VS set equals OpenMM's (sites of symmetric atoms may be matched in another order)."""
    pos = np.asarray(pos)
    vs_idx = {v.vatom.index for v in top.vsites()}
    for res, ref in zip(top.residues(), ref_per_residue):
        got = pos[[a.index for a in res.atoms() if a.index in vs_idx]]
        assert got.shape == ref.shape, res
        d = np.linalg.norm(got[:, None, :] - ref[None, :, :], axis=-1)
        assert d.min(axis=1).max() < ATOL_NM, (res, d.min(axis=1))
        assert d.min(axis=0).max() < ATOL_NM, (res, d.min(axis=0))


@pytest.mark.parametrize("pdbname", ["vsite_mix_block.pdb", "vsite_mix_alt.pdb", "vsite_mix_irregular.pdb"])
def test_paramset_weights_match_openmm(pdbname):
    pdb = app.PDBFile(os.path.join(DATA, pdbname))
    ref = _openmm_vsite_positions(pdb)
    pots, vs_params, pos = _dmff_setup(pdb)
    # one weight per XML definition: 6 BF4 sites + 2 SL sites
    assert vs_params["vsite_w2_type_2"].shape == (8,)

    _assert_same_sites(pots.topology, pots.update_func(pos, vs_params), ref)
    _assert_same_sites(pots.topology, jax.jit(pots.update_func)(pos, vs_params), ref)
    _assert_same_sites(pots.topology, pots.update_func(pos, None), ref)
    npt.assert_allclose(pots.update_func(pos, vs_params), pots.update_func(pos, None), rtol=0, atol=ATOL_NM)


def test_weight_gradient_sums_sites_of_same_definition():
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    pots, vs_params, pos = _dmff_setup(pdb)
    w0 = jnp.asarray(vs_params["vsite_w2_type_2"], dtype=jnp.float64)
    coef = jnp.asarray(np.random.default_rng(0).normal(size=pos.shape))

    def toy(w):
        return jnp.sum(coef * pots.update_func(pos, {"vsite_w2_type_2": w}))

    grad = jax.grad(toy)(w0)
    h = 1e-4
    fd = np.array([(toy(w0.at[k].add(h)) - toy(w0.at[k].add(-h))) / (2 * h) for k in range(w0.size)])
    npt.assert_allclose(grad, fd, rtol=GRAD_RTOL, atol=1e-8)

    # analytic: d/dw2 of (1 - w2) r1 + w2 r2 is r2 - r1, summed over the sites of each definition
    top = pots.topology
    vs2 = [v for v in top.vsites() if v.type == "average2"]
    ref_keys = list(dict.fromkeys(v.vatom.meta["xmlidx"] for v in vs2))
    expect = np.zeros(len(ref_keys))
    for v in vs2:
        r1, r2 = np.asarray(pos[v.atoms[0].index]), np.asarray(pos[v.atoms[1].index])
        expect[ref_keys.index(v.vatom.meta["xmlidx"])] += np.dot(np.asarray(coef[v.vatom.index]), r2 - r1)
    npt.assert_allclose(grad, expect, rtol=GRAD_RTOL, atol=1e-8)


def _fd_topology():
    """Two molecule kinds (A, B, A) carrying 2fd and 3fd sites; xmlidx set by hand."""
    base = DMFFTopology()
    chain = base.addChain()
    vslist = []
    spec = {"A": {"2fd": (10, 0.05), "3fd": (11, 0.03)},
            "B": {"2fd": (20, 0.08), "3fd": (21, -0.04)}}
    for name in ("A", "B", "A"):
        res = base.addResidue(name, chain)
        a = [base.addAtom(f"X{i}", app.element.carbon, res) for i in range(3)]
        base.addBond(a[0], a[1])
        base.addBond(a[0], a[2])
        (x2, d2), (x3, d3) = spec[name]["2fd"], spec[name]["3fd"]
        vslist.append(VirtualSite("2fd", [a[0], a[1]], [d2], meta={"xmlidx": x2}))
        vslist.append(VirtualSite("3fd", [a[0], a[1], a[2]], [d3], meta={"xmlidx": x3}))
    return insertVirtualSites(base, vslist), spec


def test_fd_reference_values_and_update():
    top, spec = _fd_topology()
    paramset = ParamSet()
    update = top.buildVSiteUpdateFunction(paramset=paramset)
    prm = paramset.parameters["VirtualSite"]
    npt.assert_allclose(prm["vsite_dist_type_2fd"], [[0.05], [0.08]])
    npt.assert_allclose(prm["vsite_dist_type_3fd"], [[0.03], [-0.04]])

    rng = np.random.default_rng(3)
    pos = np.zeros((top.getNumAtoms(), 3))
    vs_idx = {v.vatom.index for v in top.vsites()}
    real = [a.index for a in top.atoms() if a.index not in vs_idx]
    pos[real] = rng.normal(scale=0.2, size=(len(real), 3))
    pos = jnp.asarray(pos)

    expect = np.array(pos)
    for v in top.vsites():
        r = [np.asarray(pos[a.index]) for a in v.atoms]
        d = v.weights[0]
        if v.type == "2fd":
            u = (r[0] - r[1]) / np.linalg.norm(r[0] - r[1])
        else:
            rji = (r[0] - r[1]) / np.linalg.norm(r[0] - r[1])
            rki = (r[0] - r[2]) / np.linalg.norm(r[0] - r[2])
            u = (rji + rki) / np.linalg.norm(rji + rki)
        expect[v.vatom.index] = r[0] + d * u
    npt.assert_allclose(update(pos, None), expect, atol=1e-12)
    npt.assert_allclose(update(pos, prm), expect, atol=1e-12)

    # a changed paramset value moves exactly the sites of that definition
    prm2 = dict(prm)
    prm2["vsite_dist_type_2fd"] = prm["vsite_dist_type_2fd"].at[1, 0].set(0.1)
    moved = np.asarray(update(pos, prm2))
    for v in top.vsites():
        changed = v.type == "2fd" and v.vatom.meta["xmlidx"] == 20
        assert np.allclose(moved[v.vatom.index], expect[v.vatom.index]) != changed, v
