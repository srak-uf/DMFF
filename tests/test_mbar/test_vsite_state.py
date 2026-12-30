"""OpenMMSampleState must evaluate a frame with virtual sites rebuilt from their
parent atoms, not at the positions stored in the trajectory.

Trajectory files keep virtual sites only to limited precision (xtc: 1e-3 nm).
With charged virtual sites that rounding shifts the energy frame by frame, so
the MBAR reference energies stop matching the Hamiltonian that was sampled and
the effective sample size drops even when the parameters have not changed.
"""
import os

import mdtraj as md
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from dmff.mbar import OpenMMSampleState

# Diatomic with a charged midpoint virtual site (like the off-atom charges of BF4-).
FF_XML = """<ForceField>
 <AtomTypes>
  <Type name="tA" class="A" element="C" mass="12.0"/>
  <Type name="tB" class="B" element="O" mass="16.0"/>
  <Type name="tV" class="V" mass="0.0"/>
 </AtomTypes>
 <Residues>
  <Residue name="DIM">
   <Atom name="A" type="tA"/>
   <Atom name="B" type="tB"/>
   <Atom name="V" type="tV"/>
   <VirtualSite type="average2" siteName="V" atomName1="A" atomName2="B" weight1="0.5" weight2="0.5"/>
   <Bond atomName1="A" atomName2="B"/>
  </Residue>
 </Residues>
 <HarmonicBondForce>
  <Bond class1="A" class2="B" length="0.12" k="300000.0"/>
 </HarmonicBondForce>
 <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
  <Atom type="tA" charge="0.4" sigma="0.34" epsilon="0.4"/>
  <Atom type="tB" charge="0.4" sigma="0.30" epsilon="0.6"/>
  <Atom type="tV" charge="-0.8" sigma="1.0" epsilon="0.0"/>
 </NonbondedForce>
</ForceField>
"""

BOX_NM = 3.0
N_SIDE = 3


def _write_inputs(tmp_path):
    """Force field XML and a PDB of the real atoms only (no virtual sites)."""
    xml = tmp_path / "dim.xml"
    xml.write_text(FF_XML)
    top = app.Topology()
    chain = top.addChain()
    pos = []
    spacing = BOX_NM / N_SIDE
    rng = np.random.default_rng(0)
    for i in range(N_SIDE):
        for j in range(N_SIDE):
            for k in range(N_SIDE):
                res = top.addResidue("DIM", chain)
                a = top.addAtom("A", app.element.carbon, res)
                b = top.addAtom("B", app.element.oxygen, res)
                top.addBond(a, b)
                c = (np.array([i, j, k]) + 0.5) * spacing + rng.normal(0, 0.05, 3)
                d = rng.normal(size=3)
                d *= 0.06 / np.linalg.norm(d)
                pos += [mm.Vec3(*(c - d)), mm.Vec3(*(c + d))]
    top.setPeriodicBoxVectors(np.eye(3) * BOX_NM * unit.nanometer)
    pdb = tmp_path / "dim.pdb"
    with open(pdb, "w") as f:
        app.PDBFile.writeFile(top, pos * unit.nanometer, f)
    return str(xml), str(pdb)


def _frame_with_exact_vsites(xml, pdb):
    """Positions incl. virtual sites placed exactly, as an mdtraj frame."""
    ff = app.ForceField(xml)
    pdbobj = app.PDBFile(pdb)
    modeller = app.Modeller(pdbobj.topology, pdbobj.getPositions())
    modeller.addExtraParticles(ff)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME,
                             nonbondedCutoff=0.9 * unit.nanometer, constraints=None)
    ctx = mm.Context(system, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*(np.eye(3) * BOX_NM))
    ctx.setPositions(modeller.getPositions())
    ctx.computeVirtualSites()
    xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    is_vsite = np.array([system.isVirtualSite(i) for i in range(system.getNumParticles())])
    traj = md.Trajectory(np.asarray(xyz)[None], md.Topology.from_openmm(modeller.topology),
                         unitcell_lengths=np.array([[BOX_NM] * 3]),
                         unitcell_angles=np.array([[90.0] * 3]))
    return traj, is_vsite


@pytest.mark.parametrize("shift_nm", [5e-4, 2e-2])
def test_vsites_are_rebuilt(tmp_path, shift_nm):
    xml, pdb = _write_inputs(tmp_path)
    exact, is_vsite = _frame_with_exact_vsites(xml, pdb)
    assert is_vsite.sum() == N_SIDE ** 3

    # Same frame, but the virtual sites are moved (xtc rounding or worse).
    moved = exact.slice(0, copy=True)
    rng = np.random.default_rng(1)
    moved.xyz[0, is_vsite] += rng.uniform(-shift_nm, shift_nm, (is_vsite.sum(), 3))

    state = OpenMMSampleState("dim", xml, pdb, temperature=300.0, pressure=0.0,
                              platform="Reference", nonbondedMethod="PME",
                              nonbondedCutoff=0.9 * unit.nanometer)
    e_exact = state.calc_energy_frame(exact)
    e_moved = state.calc_energy_frame(moved)

    # The test is only meaningful if the moved sites would change the energy.
    state.ctx.setPositions(moved.openmm_positions(0))
    e_raw = state.ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert abs(e_raw - e_exact) > 1e-3

    assert e_moved == pytest.approx(e_exact, rel=1e-9, abs=1e-6)


def test_trajectory_energy_does_not_use_the_stored_sites():
    """The neighbour list too has to follow the rebuilt sites, also inside a gradient."""
    import jax
    import jax.numpy as jnp
    import mdtraj as md
    import openmm.app as app
    import openmm.unit as unit
    from dmff import Hamiltonian
    from dmff.mbar import buildInputEnergyFunction, buildTrajEnergyFunction

    data = os.path.join(os.path.dirname(__file__), "..", "data")
    pdb = app.PDBFile(os.path.join(data, "vsite_mix_block.pdb"))
    pdb.topology.setPeriodicBoxVectors(np.eye(3) * 3.0 * unit.nanometer)
    ham = Hamiltonian(os.path.join(data, "vsite_mix_sl_bf4.xml"))
    pots = ham.createPotential(pdb.topology, nonbondedMethod=app.PME,
                               nonbondedCutoff=0.5 * unit.nanometer)
    top, params = pots.topology, ham.paramset.parameters
    sites = [v.vatom.index for v in top.vsites()]
    xyz = np.zeros((1, top.getNumAtoms(), 3))
    xyz[0, [i for i in range(top.getNumAtoms()) if i not in sites]] = (
        pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    placed = np.array(pots.update_func(jnp.asarray(xyz[0]), params["VirtualSite"]))[None]

    def energy(stored):
        traj = md.Trajectory(stored, None, unitcell_lengths=np.full((1, 3), 3.0),
                             unitcell_angles=np.full((1, 3), 90.0))
        func = buildTrajEnergyFunction(pots.getPotentialFunc(), pots.meta["cov_map"], 0.5,
                                       useFreud=False, useRS=True, nblist_workers=1)
        # other ways to call it give the same energy, up to the float32 rounding of
        # the sites; pairs of misplaced sites change it by 38 kJ/mol
        plain = float(func(traj, params)[0])
        assert float(func(traj, ham.paramset)[0]) == pytest.approx(plain, abs=1e-4)
        # under jit there are no weights to place the sites of the neighbour list with;
        # the inputs made outside can be used there
        with pytest.raises(ValueError, match="buildInputEnergyFunction"):
            jax.jit(lambda p: func(traj, p))(params)
        # with fixed weights nothing is missing
        fixed_sites = jax.jit(lambda p: func(traj, {**p, "VirtualSite": params["VirtualSite"]}))
        others = {k: v for k, v in params.items() if k != "VirtualSite"}
        assert float(fixed_sites(others)[0]) == pytest.approx(plain, abs=1e-4)
        _, *inputs = func(traj, params, return_input=True)
        inner = jax.jit(buildInputEnergyFunction(pots.getPotentialFunc()))
        assert float(inner(*inputs, params)[0]) == pytest.approx(plain, abs=1e-4)
        return jax.value_and_grad(lambda p: func(traj, p)[0])(params)

    (e_far, g_far), (e_placed, g_placed) = energy(xyz), energy(placed)
    assert float(e_far) == pytest.approx(float(e_placed), abs=1e-6)
    np.testing.assert_allclose(g_far["NonbondedForce"]["charge"],
                               g_placed["NonbondedForce"]["charge"], rtol=1e-6)


def test_sites_are_placed_without_any_parameters():
    from dmff.mbar import _place_vsites

    xyz = np.arange(12.0).reshape((2, 2, 3))
    for parameters in (None, {}):
        placed = _place_vsites(
            lambda pos, prms: pos if prms["VirtualSite"] is None else 0 * pos, xyz, parameters)
        np.testing.assert_allclose(placed, xyz)
