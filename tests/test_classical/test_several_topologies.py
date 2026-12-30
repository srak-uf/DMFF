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

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _force_field(path, force):
    """Sulfolane and BF4- with charges in the residues, without virtual sites"""
    tree = ET.parse(os.path.join(DATA, "vsite_mix_sl_bf4.xml"))
    root = tree.getroot()
    for residue in root.find("Residues"):
        sites = {site.get("siteName") for site in residue.findall("VirtualSite")}
        for node in list(residue):
            if node.tag == "VirtualSite" or (node.tag == "Atom" and node.get("name") in sites):
                residue.remove(node)
    if force == "CoulombForce":
        for node in list(root):
            if node.tag.endswith("Force"):
                root.remove(node)
        ET.SubElement(root, "CoulombForce", coulomb14scale="0.8333333333333334")
    tree.write(path)
    return str(path)


def _system(name, keep=None):
    pdb = app.PDBFile(os.path.join(DATA, f"vsite_mix_{name}.pdb"))
    modeller = app.Modeller(pdb.topology, pdb.getPositions())
    if keep is not None:
        modeller.delete([r for r in modeller.topology.residues() if r.name != keep])
    return modeller.topology, modeller.getPositions()


def _energy(ham, system):
    topology, positions = system
    pots = ham.createPotential(topology, nonbondedMethod=app.NoCutoff)
    pos = jnp.array([list(p.value_in_unit(unit.nanometer)) for p in positions])
    i, j = np.triu_indices(len(pos), k=1)
    pairs = jnp.array(np.stack([i, j, np.asarray(pots.meta["cov_map"])[i, j]], axis=1))
    func = pots.getPotentialFunc()
    return lambda params: func(pos, jnp.eye(3) * 10.0, pairs, params)


@pytest.mark.parametrize("force", ["NonbondedForce", "CoulombForce"])
def test_energies_and_gradients_do_not_depend_on_other_topologies(tmp_path, force):
    xml = _force_field(tmp_path / "ff.xml", force)
    names = {r.name for r in _system("block")[0].residues()}
    assert len(names) == 2
    systems = [_system("block"), _system("alt"), _system("irregular")]
    systems += [_system("block", keep=name) for name in sorted(names)]

    def charge_gradient(energy, params):
        return np.sort(np.asarray(jax.grad(energy)(params)[force]["charge"]))

    alone = []
    for system in systems:
        ham = Hamiltonian(xml)
        energy = _energy(ham, system)
        params = ham.getParameters().parameters
        alone.append((float(energy(params)), charge_gradient(energy, params)))

    for order in (range(len(systems)), reversed(range(len(systems)))):
        ham = Hamiltonian(xml)
        energies = {i: _energy(ham, systems[i]) for i in order}
        params = ham.getParameters().parameters
        for i, energy in energies.items():
            assert float(energy(params)) == pytest.approx(alone[i][0], rel=1e-9)
            gradient = charge_gradient(energy, params)
            # charges this system does not have get no gradient
            nonzero = alone[i][1][alone[i][1] != 0]
            np.testing.assert_allclose(gradient[gradient != 0], nonzero, rtol=1e-6)


def test_charges_are_in_the_order_of_the_xml(tmp_path):
    xml = _force_field(tmp_path / "ff.xml", "NonbondedForce")
    expected = [float(a.get("charge")) for a in ET.parse(xml).getroot().find("Residues").iter("Atom")]
    for name in sorted({r.name for r in _system("block")[0].residues()}):
        ham = Hamiltonian(xml)
        _energy(ham, _system("block", keep=name))
        np.testing.assert_allclose(ham.getParameters()["NonbondedForce"]["charge"], expected)
