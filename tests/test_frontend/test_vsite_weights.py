"""Virtual-site weights passed through the paramset must reach the right sites.

``Hamiltonian`` stores one weight per virtual-site definition in
``paramset["VirtualSite"]``, in XML order.  ``update_func(pos, params)`` has to hand
every site the weight of its own definition, whatever the order and number of
molecule kinds in the topology.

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
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from dmff import Hamiltonian
from dmff.api.topology import DMFFTopology
from dmff.api.vsite import VirtualSite
from dmff.api.vstools import insertVirtualSites
from dmff.operators import SMARTSVSiteOperator, TemplateATypeOperator, TemplateVSiteOperator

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

    # float32 is too coarse for the finite differences below
    pos = pos.astype(jnp.float64)

    def toy(w):
        return jnp.sum(coef * pots.update_func(pos, {"vsite_w2_type_2": w}))

    grad = jax.grad(toy)(w0)
    h = 1e-4
    fd = np.array([(toy(w0.at[k].add(h)) - toy(w0.at[k].add(-h))) / (2 * h) for k in range(w0.size)])
    npt.assert_allclose(grad, fd, rtol=GRAD_RTOL, atol=1e-8)

    # analytic: d/dw2 of (1 - w2) r1 + w2 r2 is r2 - r1, summed over the sites of each definition
    top = pots.topology
    vs2 = [v for v in top.vsites() if v.type == "average2"]
    expect = np.zeros(w0.size)
    for v in vs2:
        r1, r2 = np.asarray(pos[v.atoms[0].index]), np.asarray(pos[v.atoms[1].index])
        expect[v.meta["vsidx"]] += np.dot(np.asarray(coef[v.vatom.index]), r2 - r1)
    npt.assert_allclose(grad, expect, rtol=GRAD_RTOL, atol=1e-8)


def _fd_topology():
    """Two molecule kinds (A, B, A) carrying 2fd and 3fd sites; vsidx set by hand."""
    base = DMFFTopology()
    chain = base.addChain()
    vslist = []
    spec = {"A": {"2fd": (0, 0.05), "3fd": (0, 0.03)},
            "B": {"2fd": (1, 0.08), "3fd": (1, -0.04)}}
    for name in ("A", "B", "A"):
        res = base.addResidue(name, chain)
        a = [base.addAtom(f"X{i}", app.element.carbon, res) for i in range(3)]
        base.addBond(a[0], a[1])
        base.addBond(a[0], a[2])
        (x2, d2), (x3, d3) = spec[name]["2fd"], spec[name]["3fd"]
        vslist.append(VirtualSite("2fd", [a[0], a[1]], [d2], meta={"vsidx": x2}))
        vslist.append(VirtualSite("3fd", [a[0], a[1], a[2]], [d3], meta={"vsidx": x3}))
    return insertVirtualSites(base, vslist), spec


def test_fd_update():
    top, spec = _fd_topology()
    update = top.buildVSiteUpdateFunction()
    prm = {"vsite_dist_type_2fd": jnp.array([[0.05], [0.08]]),
           "vsite_dist_type_3fd": jnp.array([[0.03], [-0.04]])}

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
        changed = v.type == "2fd" and v.meta["vsidx"] == 1
        assert np.allclose(moved[v.vatom.index], expect[v.vatom.index]) != changed, v


# ------------------------------------------------------- against OpenMM alone
def _asymmetric_bf4(path, site=None, dw=0.0):
    """The test force field with different weights and charges on the BF4- sites,
    written to ``path``; ``dw`` is added to weight2 of ``site``."""
    tree = ET.parse(XML)
    bf4 = tree.getroot().find("Residues")[0]
    charges = {a.get("name"): a for a in bf4.findall("Atom")}
    for i, vs in enumerate(bf4.findall("VirtualSite")):
        name = vs.get("siteName")
        w2 = 0.1 * (i + 1) + (dw if name == site else 0.0)
        vs.set("weight1", repr(1.0 - w2))
        vs.set("weight2", repr(w2))
        charges[name].set("charge", repr(-0.02 * (i + 1)))
    for i in range(4):
        charges[f"F{i + 1}"].set("charge", repr(-0.2 - 0.03 * i))
    tree.write(path)
    return str(path)


def _openmm_energy(xml, pdb):
    """Potential energy in kJ/mol, NoCutoff, OpenMM Reference"""
    ff = app.ForceField(xml)
    modeller = app.Modeller(pdb.topology, pdb.getPositions())
    modeller.addExtraParticles(ff)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(modeller.getPositions())
    ctx.computeVirtualSites()
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def _dmff_energy(ham, pdb):
    """``energy(params)`` in kJ/mol of a structure, NoCutoff"""
    pots = ham.createPotential(pdb.topology, nonbondedMethod=app.NoCutoff)
    top = pots.topology
    vs_idx = {v.vatom.index for v in top.vsites()}
    pos = np.zeros((top.getNumAtoms(), 3))
    pos[[a.index for a in top.atoms() if a.index not in vs_idx]] = (
        pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    n = len(pos)
    i, j = np.triu_indices(n, 1)
    pairs = jnp.asarray(np.stack([i, j, np.asarray(pots.meta["cov_map"])[i, j]], axis=1))
    efunc = pots.getPotentialFunc()
    return lambda params: efunc(jnp.asarray(pos), jnp.eye(3) * 10.0, pairs, params)


PDBS = ["vsite_mix_block.pdb", "vsite_mix_alt.pdb", "vsite_mix_irregular.pdb"]


# Which F of a BF4- is F1 is a free choice, made by DMFF and OpenMM on their own. In the
# block PDB they choose differently, so unequal F atoms or sites cannot be compared there.
@pytest.mark.parametrize("pdbname", PDBS[1:])
def test_energy_of_a_symmetric_molecule_with_unequal_sites_matches_openmm(pdbname, tmp_path):
    pdb = app.PDBFile(os.path.join(DATA, pdbname))
    xml = _asymmetric_bf4(tmp_path / "ff.xml")
    ham = Hamiltonian(xml)
    energy = _dmff_energy(ham, pdb)(ham.paramset.parameters)
    npt.assert_allclose(energy, _openmm_energy(xml, pdb), atol=2e-2)


@pytest.mark.parametrize("site", ["V12", "V23", "V34"])
def test_weight_gradient_matches_a_perturbed_xml_in_openmm(site, tmp_path):
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    ham = Hamiltonian(_asymmetric_bf4(tmp_path / "ff.xml"))
    grad = jax.grad(_dmff_energy(ham, pdb))(ham.paramset.parameters)
    h = 1e-4
    up, down = (_openmm_energy(_asymmetric_bf4(tmp_path / f"{d}.xml", site, d), pdb) for d in (h, -h))
    number = ["V12", "V13", "V14", "V23", "V24", "V34"].index(site)
    npt.assert_allclose(grad["VirtualSite"]["vsite_w2_type_2"][number], (up - down) / (2 * h), rtol=1e-3)


def test_values_are_stored_in_xml_order_before_any_topology():
    params = Hamiltonian(XML).paramset.parameters["VirtualSite"]
    npt.assert_allclose(params["vsite_w2_type_2"], [0.5] * 6 + [-0.25] * 2)


def test_topologies_of_one_hamiltonian_share_the_values():
    """Another molecule order, and a box holding only one of the molecules."""
    ham = Hamiltonian(XML)
    params = ham.paramset.parameters
    for pdbname in PDBS:
        pdb = app.PDBFile(os.path.join(DATA, pdbname))
        npt.assert_allclose(_dmff_energy(ham, pdb)(params), _openmm_energy(XML, pdb), atol=2e-2)
        for keep in (0, 3):
            part = app.Modeller(pdb.topology, pdb.getPositions())
            part.delete([r for i, r in enumerate(pdb.topology.residues()) if i != keep])
            top = TemplateVSiteOperator(ham.ffinfo)(DMFFTopology(from_top=part.topology))
            update = top.buildVSiteUpdateFunction()
            pos = jnp.asarray(np.random.default_rng(0).normal(size=(top.getNumAtoms(), 3)))
            npt.assert_allclose(update(pos, params["VirtualSite"]), update(pos, None), atol=1e-12)
    npt.assert_allclose(params["VirtualSite"]["vsite_w2_type_2"], [0.5] * 6 + [-0.25] * 2)


def test_smarts_sites_use_the_values_of_the_force_field():
    pytest.importorskip("rdkit")
    from rdkit import Chem

    dimer = os.path.join(DATA, "dimer")
    ham = Hamiltonian(os.path.join(dimer, "forcefield.xml"))
    # nothing to fit until a topology has such a site
    assert "VirtualSite" not in ham.paramset.parameters
    mol = Chem.MolFromMolFile(os.path.join(dimer, "ligand.mol"), removeHs=False)
    top = SMARTSVSiteOperator(ham.ffinfo)(DMFFTopology(from_rdmol=mol))
    assert {v.type for v in top.vsites()} == {"2fd", "3fd"}
    ham.generators = {}  # the sites only: no atom types or charges assigned here
    ham.createPotential(top)
    params = ham.paramset.parameters["VirtualSite"]
    npt.assert_allclose(params["vsite_dist_type_2fd"], [[0.16], [0.18]])
    npt.assert_allclose(params["vsite_dist_type_3fd"], [[0.04]])
    update = top.buildVSiteUpdateFunction()
    pos = jnp.asarray(np.random.default_rng(0).normal(size=(top.getNumAtoms(), 3)))
    npt.assert_allclose(update(pos, params), update(pos, None), atol=1e-12)
    # joining topologies keeps the definitions
    both = DMFFTopology()
    both.add(top)
    both.add(top)
    update2 = both.buildVSiteUpdateFunction()
    npt.assert_allclose(update2(jnp.concatenate([pos, pos + 1.0]), params)[:len(pos)], update(pos, None), atol=1e-12)


def test_too_few_values_are_refused():
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    pots, params, pos = _dmff_setup(pdb)
    with pytest.raises(ValueError, match="uses definition number 7"):
        pots.update_func(pos, {"vsite_w2_type_2": params["vsite_w2_type_2"][:6]})


# --------------------------------------------- topologies meeting other force fields
def test_joined_topologies_take_the_numbers_of_the_joint_force_field(tmp_path):
    tree = ET.parse(XML)
    residues = tree.getroot().find("Residues")
    residues.remove(residues[0])
    tree.write(tmp_path / "sl.xml")
    alone = Hamiltonian(str(tmp_path / "sl.xml")).ffinfo
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_block.pdb"))
    joint = DMFFTopology()
    for keep in (0, 1):
        part = app.Modeller(pdb.topology, pdb.getPositions())
        part.delete([r for i, r in enumerate(pdb.topology.residues()) if i != keep])
        joint.add(TemplateVSiteOperator(alone)(DMFFTopology(from_top=part.topology)))
    assert [v.meta["vsidx"] for v in joint.vsites()] == [0, 1, 0, 1]

    # sulfolane comes after the six sites of BF4- here
    ham = Hamiltonian(XML)
    joint = TemplateATypeOperator(ham.ffinfo)(joint)
    assert sorted(v.meta["vsidx"] for v in joint.vsites()) == [6, 6, 7, 7]
    update = joint.buildVSiteUpdateFunction()
    pos = jnp.asarray(np.random.default_rng(0).normal(size=(joint.getNumAtoms(), 3)))
    npt.assert_allclose(update(pos, ham.paramset.parameters["VirtualSite"]), update(pos, None), atol=1e-12)


def test_another_force_field_can_assign_the_types_again(tmp_path):
    """Its atom names and charges differ; nothing of the first one may stay."""
    tree = ET.parse(XML)
    for residue in tree.getroot().find("Residues"):
        for node in residue.iter():
            for key in ("name", "siteName", "atomName1", "atomName2"):
                if node is not residue and node.get(key) is not None:
                    node.set(key, "Q" + node.get(key))
        for atom in residue.findall("Atom"):
            atom.set("charge", "0.5")
    tree.write(tmp_path / "other.xml")
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    first = Hamiltonian(XML).ffinfo
    top = TemplateATypeOperator(first)(TemplateVSiteOperator(first)(DMFFTopology(from_top=pdb.topology)))
    top = TemplateATypeOperator(Hamiltonian(str(tmp_path / "other.xml")).ffinfo)(top)
    assert {float(a.meta["charge"]) for a in top.atoms()} == {0.5}


def test_another_force_field_can_list_the_parents_in_another_order(tmp_path):
    """The same site written from its other end: weight 1 belongs to the other atom."""
    tree = ET.parse(XML)
    for site in tree.getroot().iter("VirtualSite"):
        for key in ("atomName", "weight"):
            first, second = site.get(key + "1"), site.get(key + "2")
            site.set(key + "1", second)
            site.set(key + "2", first)
    tree.write(tmp_path / "swapped.xml")
    swapped = Hamiltonian(str(tmp_path / "swapped.xml"))
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    first = Hamiltonian(XML)
    top = TemplateATypeOperator(first.ffinfo)(
        TemplateVSiteOperator(first.ffinfo)(DMFFTopology(from_top=pdb.topology)))
    pos = jnp.asarray(np.random.default_rng(0).normal(size=(top.getNumAtoms(), 3)))
    before = top.buildVSiteUpdateFunction()(pos, first.paramset.parameters["VirtualSite"])
    top = TemplateATypeOperator(swapped.ffinfo)(top)
    update = top.buildVSiteUpdateFunction()
    npt.assert_allclose(update(pos, swapped.paramset.parameters["VirtualSite"]), before, atol=1e-6)
    npt.assert_allclose(update(pos, None), before, atol=1e-6)


def test_a_paramset_handed_to_the_update_function_is_not_ignored_silently():
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_alt.pdb"))
    ham = Hamiltonian(XML)
    top = ham.createPotential(pdb.topology, nonbondedMethod=app.NoCutoff).topology
    with pytest.warns(UserWarning, match="getParameters"):
        top.buildVSiteUpdateFunction(ham.paramset)
