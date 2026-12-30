# Change Log
All notable changes to this project will be documented in this file.

## [Unreleased]
### Added
- `dmff.common.nblist.build_pairs_batch`: build the neighbor lists of many frames at once, distributing frames over a pool of (forked) worker processes; freud / neighborlist_rs backends, optional `dtype=np.int32` to halve the memory of large batches.

### Changed
- Require `neighborlist-rs<=0.1.9`: the x86-64 Linux wheels of 0.1.10 to 0.3.0 use AVX-512 without checking for it, so `import dmff` died with "Illegal instruction" on other CPUs.
- `buildTrajEnergyFunction` builds the pair lists of all frames with `build_pairs_batch` instead of one frame at a time; new arguments `nblist_workers` (default: all CPUs, `1` = serial) and `nblist_chunksize`. Frame coordinates / boxes are read directly from `traj.xyz` / `traj.unitcell_vectors` instead of iterating over mdtraj frames.
- `NeighborListFreud.allocate` / `NeighborListRS.allocate` share the picklable helpers `_freud_raw_pairs` / `_rs_raw_pairs` with the batch builder.

### Fixed
- The gradients of `NonbondedForce` with respect to epsilon and sigma are finite if an atom type has `epsilon="0"`, like most virtual sites. That type counts as one without Lennard-Jones interactions and gets a zero gradient for both, so gradient steps leave it as it is. Under LJPME its gradients were infinite or NaN, with `useDispersionCorrection=True` the epsilon gradients of all types were NaN, and under the other methods its epsilon gradient was finite but huge (1e13 and more).
- The gradients under LJPME are finite for a type with `sigma="0"` too.
- The freud neighbor lists (`NeighborListFreud`, `NeighborList`, `build_pairs_batch(backend="freud")` and `buildTrajEnergyFunction` with its default `useFreud=True`) are right in monoclinic and triclinic boxes, and for atoms several boxes away. The box vectors were handed to freud as rows instead of columns, and the atoms were not wrapped, so pairs within the cutoff were missing and others were added, and energies and forces were wrong without an error. Orthorhombic boxes with atoms in or near them were right, and so were the neighborlist_rs lists.
- These lists now raise `The AABBQuery r_max is too large for this box` in a tilted box if the cutoff is more than half the distance between two opposite faces, as they did in an orthorhombic one. The minimum image of the energy functions is not reliable beyond that either.
- `NonbondedForce` potentials made from one `Hamiltonian` for several topologies keep their own charge assignment. All of them used that of the last topology, so the energy of the others was wrong without an error when the molecules came in another order or number.
- `NonbondedForce` with charges in the residues works for a topology that has only some of the residues. `paramset["NonbondedForce"]["charge"]` always has one value per atom of the XML. Topologies typed by different force fields are refused in one `Hamiltonian`, as they count the charges differently.

## [0.2.0] - 2026-04-07
### Added
- Lennard-Jones PME implementation
- Fast MBAR calculation with neighbor list reuse (skip making neighbor list during weight estimation)

### Changed
- setup.py to pyproject.toml
- Ethresh of PME was changed from 1e-6 to 0.0005 (OpenMM default)
- Fix xml parsing of virtual site for openmm newversion
- Virtual site support improved for MBAR calculations
- Charge handling: use XML charges exclusively without PDB additions to eliminate duplicates

### Fixed
- Fix average2 and 3 virtual site implementation
- Fix multi residues with virtual site case in templatetype.py
- Fix PeriodicTorsionGenerator in classical.py
- Fix setting.py for new jax version
- Fix HarmonicAngleGenerator in classical.py
- Remove duplicate map_charge.append line in charge mapping
- Support atoms not defined in XML templates with clear error messages
- Fixed charge ordering to follow XML residue template order 
