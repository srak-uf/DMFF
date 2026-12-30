"""Potentials of several topologies made from one Hamiltonian must not disturb each other."""
import os
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from dmff import Hamiltonian
from dmff.utils import DMFFException

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
# sulfolane and BF4-, both with charged virtual sites
XML = os.path.join(DATA, "vsite_mix_sl_bf4.xml")


def _system(name, keep=None):
    pdb = app.PDBFile(os.path.join(DATA, f"vsite_mix_{name}.pdb"))
    modeller = app.Modeller(pdb.topology, pdb.getPositions())
    if keep is not None:
        modeller.delete([r for r in modeller.topology.residues() if r.name != keep])
    return modeller.topology, modeller.getPositions()


NAMES = sorted({r.name for r in _system("block")[0].residues()})


def _energy(ham, system):
    topology, positions = system
    pots = ham.createPotential(topology, nonbondedMethod=app.NoCutoff)
    sites = {v.vatom.index for v in pots.topology.vsites()}
    pos = np.zeros((pots.topology.getNumAtoms(), 3))
    pos[[i for i in range(len(pos)) if i not in sites]] = [
        list(p.value_in_unit(unit.nanometer)) for p in positions]
    i, j = np.triu_indices(len(pos), k=1)
    pairs = jnp.array(np.stack([i, j, np.asarray(pots.meta["cov_map"])[i, j]], axis=1))
    func = pots.getPotentialFunc()
    return lambda params: func(jnp.array(pos), jnp.eye(3) * 10.0, pairs, params)


@pytest.mark.parametrize("backwards", [False, True])
def test_energies_and_gradients_do_not_depend_on_other_topologies(backwards):
    systems = [_system("block"), _system("alt"), _system("irregular")]
    systems += [_system("block", keep=name) for name in NAMES]
    order = range(len(systems))[:: -1 if backwards else 1]
    together = Hamiltonian(XML)
    energies = {i: _energy(together, systems[i]) for i in order}
    # not the initial values, so that charges in wrong places show
    params = together.getParameters().parameters
    charge = params["NonbondedForce"]["charge"]
    params["NonbondedForce"]["charge"] = charge + 0.01 * jnp.arange(charge.size)
    for i in order:
        alone = _energy(Hamiltonian(XML), systems[i])
        (e, g), (e_alone, g_alone) = (
            jax.value_and_grad(func)(params) for func in (energies[i], alone))
        assert float(e) == pytest.approx(float(e_alone), rel=1e-9)
        np.testing.assert_allclose(g["NonbondedForce"]["charge"],
                                   g_alone["NonbondedForce"]["charge"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("keep", [None, *NAMES])
def test_charges_are_those_of_the_xml_in_its_order(keep):
    expected = [float(atom.get("charge"))
                for atom in ET.parse(XML).getroot().find("Residues").iter("Atom")]
    ham = Hamiltonian(XML)
    _energy(ham, _system("block", keep=keep))
    np.testing.assert_allclose(ham.getParameters()["NonbondedForce"]["charge"], expected)


def test_a_topology_typed_by_a_larger_force_field(tmp_path):
    """Its atoms are counted by that force field"""
    tree = ET.parse(XML)
    residues = tree.getroot().find("Residues")
    for residue in list(residues):
        if residue is not residues[-1]:
            residues.remove(residue)
    tree.write(tmp_path / "small.xml")
    full, small = Hamiltonian(XML), Hamiltonian(str(tmp_path / "small.xml"))
    pdb = app.PDBFile(os.path.join(DATA, "vsite_mix_block.pdb"))
    typed = full.createPotential(pdb.topology, nonbondedMethod=app.NoCutoff).topology
    small.createPotential(typed, nonbondedMethod=app.NoCutoff)
    np.testing.assert_allclose(small.getParameters()["NonbondedForce"]["charge"],
                               full.getParameters()["NonbondedForce"]["charge"])
    # again is fine, but not together with one typed by the small force field itself
    small.createPotential(typed, nonbondedMethod=app.NoCutoff)
    with pytest.raises(DMFFException, match="another force field"):
        small.createPotential(_system("block", keep="SL")[0],
                              nonbondedMethod=app.NoCutoff)


def test_topologies_counted_in_another_order_are_not_mixed(tmp_path):
    tree = ET.parse(XML)
    residues = tree.getroot().find("Residues")
    residues[:] = residues[::-1]
    tree.write(tmp_path / "reversed.xml")
    topology = _system("block")[0]
    typed = Hamiltonian(str(tmp_path / "reversed.xml")).createPotential(
        topology, nonbondedMethod=app.NoCutoff).topology
    ham = Hamiltonian(XML)
    ham.createPotential(topology, nonbondedMethod=app.NoCutoff)
    with pytest.raises(DMFFException, match="another force field"):
        ham.createPotential(typed, nonbondedMethod=app.NoCutoff)
