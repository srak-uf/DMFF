import numpy as np
try:
    import mdtraj as md
except ImportError:
    import warnings
    warnings.warn("MDTraj not installed. MBAREstimator is not available.")

try:
    from pymbar import MBAR
except ImportError:
    MBAR = None
    import warnings
    warnings.warn("MBAR not installed, MBAREstimator for multiple states is not available.")

from .settings import update_jax_precision, PRECISION
update_jax_precision(PRECISION)
import jax
import jax.numpy as jnp
from jax import grad
from tqdm import tqdm, trange
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from .common.nblist import NeighborListFreud, NeighborListRS, build_pairs_batch
import psutil
import os
import time


def _resolve_batch_size(batch_size):
    """Frames per chunk; ``None`` falls back to ``$DMFF_ENERGY_BATCH_SIZE``."""
    if batch_size is None:
        env = os.environ.get("DMFF_ENERGY_BATCH_SIZE", "").strip()
        batch_size = int(env) if env else None
    if batch_size is not None and batch_size <= 0:
        batch_size = None
    return batch_size


def _map_frames(frame_func, batch_size, *frame_args):
    """Evaluate ``frame_func`` on every frame.

    ``batch_size=None`` vectorises over all frames at once (``jax.vmap``),
    the fastest route but one whose memory grows with the number of frames,
    and under reverse-mode differentiation every intermediate of every
    frame is kept alive. With an integer, frames are processed ``batch_size``
    at a time and each chunk is rematerialised (``jax.checkpoint``), so only
    one chunk's intermediates are resident in both the forward and the
    backward pass. The result is the same.

    The chunks are a Python loop rather than ``jax.lax.map``: differentiating
    the PME reciprocal-space scatter inside a scan fails in JAX 0.5
    ("Slice size at index 0 in gather op is out of range").
    """
    n_frames = frame_args[0].shape[0]
    # None, e.g. the boxes of a system without a cell, is handed on to every frame
    counts = [a.shape[0] for a in frame_args if a is not None]
    if any(count != n_frames for count in counts):
        raise ValueError(f"Inputs differ in their number of frames: {counts}")
    if batch_size is None or n_frames == 0:
        return jax.vmap(frame_func)(*frame_args)
    chunk_func = jax.checkpoint(jax.vmap(frame_func))
    return jnp.concatenate(
        [
            chunk_func(*(None if a is None else a[i : i + batch_size] for a in frame_args))
            for i in range(0, n_frames, batch_size)
        ]
    )


def _place_vsites(place, xyz, parameters):
    """Rebuild the virtual sites of all frames, as a numpy array.

    A neighbor list needs numbers, which the parameters do not have under
    ``jax.jit``. Lists for any other values would be silently wrong.
    """
    parameters = getattr(parameters, "parameters", parameters) or {}
    # inside, or constants would become tracers when only other parameters are traced
    with jax.ensure_compile_time_eval():
        fixed = jax.lax.stop_gradient({"VirtualSite": parameters.get("VirtualSite")})
        if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(fixed)):
            raise ValueError(
                "The neighbor lists depend on the virtual-site parameters, which have no value "
                "inside jax.jit. Call the function of buildTrajEnergyFunction outside of jit (with "
                "return_input=True), and jit that of buildInputEnergyFunction on the inputs it returns."
            )
        return np.asarray(jax.vmap(lambda pos: place(pos, fixed))(jnp.array(xyz)))


def buildTrajEnergyFunction(
    potential_func,
    cov_map,
    cutoff,
    usePBC=True,
    useFreud=True,
    useRS=False,
    ensemble="nvt",
    pressure=1.0,
    nblist_workers=None,
    nblist_chunksize=None,
    batch_size=None,
):
    """Build a function ``energy_function(traj, parameters)`` that evaluates
    ``potential_func`` on every frame of an mdtraj trajectory.

    Neighbor lists of all frames are built in a batch with
    :func:`dmff.common.nblist.build_pairs_batch`, distributing frames over
    ``nblist_workers`` processes (default: all CPUs; ``1`` = serial).
    ``nblist_chunksize`` frames are sent to a worker per task (default:
    chosen automatically).

    ``batch_size`` frames are evaluated at a time on the device (default:
    ``$DMFF_ENERGY_BATCH_SIZE``, or all frames at once when unset); see
    :func:`_map_frames`.

    With virtual sites, pass the function of :meth:`Potential.getPotentialFunc`
    itself, or one that keeps its ``place_vsites`` attribute (``jax.jit`` does):
    the neighbor lists are built from the sites it rebuilds. For the same reason
    ``energy_function`` then cannot be called inside ``jax.jit`` with the
    virtual-site parameters among the traced ones; ``jax.value_and_grad`` is fine.
    """
    batch_size = _resolve_batch_size(batch_size)
    if useFreud and useRS:
        raise ValueError("Cannot use both Freud and RS neighbor list.")
    if usePBC and not (useFreud or useRS):
        raise ValueError("Please specify either useFreud or useRS as True.")
    nblist_backend = "freud" if useFreud else "rs"

    def energy_function(traj, parameters, return_input=False):
        n_atoms = traj.n_atoms
        xyz_np = np.asarray(traj.xyz)
        box_np = np.asarray(traj.unitcell_vectors)
        if usePBC:
            # The pairs have to belong to the sites the energy is taken with. The
            # stored ones are rounded, and OpenMM may list them in another order.
            place = getattr(potential_func, "place_vsites", None)
            if place is not None:
                xyz_np = _place_vsites(place, xyz_np, parameters)
            pairs_jax = build_pairs_batch(
                xyz_np,
                box_np,
                cutoff,
                cov_map,
                backend=nblist_backend,
                n_workers=nblist_workers,
                chunksize=nblist_chunksize,
            )
        else:
            ia, ib = np.triu_indices(n_atoms, k=1)
            pair_full = np.stack(
                [ia, ib, np.asarray(cov_map)[ia, ib]], axis=1
            ).astype(int)
            pairs_jax = np.broadcast_to(pair_full, (traj.n_frames,) + pair_full.shape)
        pairs_jax = jnp.array(pairs_jax)
        pos_list = jnp.array(xyz_np)
        vol_list = jnp.array(traj.unitcell_volumes)
        box_list = jnp.array(box_np)
        if ensemble.upper() == "NVT":
            ensemble_cns = 0.0
        elif ensemble.upper() == "NPT":
            ensemble_cns = 1.0

        time_begin = time.time()
        process = psutil.Process(os.getpid())
        print(
            f"Init Energy calc: Memory Usage: {process.memory_info().rss / 1024**2:.2f} MB"
        )
        eners = _map_frames(
            lambda pos, box, pairs, vol: potential_func(pos, box, pairs, parameters)
            + ensemble_cns * pressure * 0.06023 * vol,
            batch_size,
            pos_list, box_list, pairs_jax, vol_list,
        )
        time_ener = time.time() - time_begin
        process = psutil.Process(os.getpid())

        # eners__ = jax.vmap(
        #     lambda pos, box, pairs, vol: potential_func(pos, box, pairs, parameters)
        # )(pos_list, box_list, pairs_jax, vol_list)

        # print(eners__[0:3])

        if return_input:
            return eners, pos_list, box_list, pairs_jax, vol_list
        else:
            return eners

    return energy_function


def buildInputEnergyFunction(
    potential_func,
    ensemble="nvt",
    pressure=1.0,
    batch_size=None,
):
    """Same as :func:`buildTrajEnergyFunction` but on precomputed inputs."""
    batch_size = _resolve_batch_size(batch_size)

    def energy_function(pos_list, box_list, pairs_list, vol_list, parameters):
        if ensemble.upper() == "NVT":
            ensemble_cns = 0.0
        elif ensemble.upper() == "NPT":
            ensemble_cns = 1.0

        time_begin = time.time()
        process = psutil.Process(os.getpid())
        print(
            f"Init Energy calc: Memory Usage: {process.memory_info().rss / 1024**2:.2f} MB"
        )
        eners = _map_frames(
            lambda pos, box, pairs, vol: potential_func(pos, box, pairs, parameters)
            + ensemble_cns * pressure * 0.06023 * vol,
            batch_size,
            pos_list, box_list, pairs_list, vol_list,
        )

        # eners__ = jax.vmap(
        #     lambda pos, box, pairs, vol: potential_func(pos, box, pairs, parameters)
        # )(pos_list, box_list, pairs_list, vol_list)

        # print(eners__[0:3])

        time_ener = time.time() - time_begin
        process = psutil.Process(os.getpid())
        print(
            f"Energy calc: {time_ener:.2f} sec. Memory Usage: {process.memory_info().rss / 1024**2:.2f} MB"
        )
        return eners

    return energy_function


class TargetState:
    def __init__(self, temperature, energy_function):
        self._temperature = temperature
        self._efunc = energy_function

    def calc_energy(self, trajectory, parameters, return_input=False):
        beta = 1.0 / self._temperature / 8.314 * 1000.0
        if return_input:
            eners, *input = self._efunc(trajectory, parameters, return_input=True)
        else:
            eners = self._efunc(trajectory, parameters)
        ulist = jnp.concatenate([beta * e.reshape((1,)) for e in eners])
        if return_input:
            return ulist, input
        return ulist

    def calc_energy_input(self, *input, parameters):
        beta = 1.0 / self._temperature / 8.314 * 1000.0
        eners = self._efunc(*input, parameters)
        ulist = jnp.concatenate([beta * e.reshape((1,)) for e in eners])
        return ulist


class SampleState:
    def __init__(self, temperature, name):
        self._temperature = temperature
        self.name = name

    def calc_energy_frame(self, frame):
        return 0.0

    def calc_energy(self, trajectory):
        # return beta * u
        beta = 1.0 / self._temperature / 8.314 * 1000.0
        eners = []
        for frame in tqdm(trajectory):
            e = self.calc_energy_frame(frame)
            eners.append(e * beta)
        return jnp.array(eners)


class OpenMMSampleState(SampleState):
    def __init__(
        self,
        name,
        parameter,
        topology,
        temperature=300.0,
        pressure=0.0,
        useDispersionCorrection=False,
        useSwitchingFunction=False,
        platform="CPU",
        properties={},
        **args
    ):
        super(OpenMMSampleState, self).__init__(temperature, name)
        self._pressure = pressure
        # create a context
        pdb = app.PDBFile(topology)
        ff = app.ForceField(parameter)
        
        # Virtual site
        modeller = app.Modeller(pdb.topology, pdb.getPositions())
        modeller.addExtraParticles(ff)
        pos = modeller.getPositions()
        topology = modeller.topology

        # default settings
        if "nonbondedMethod" not in args:
            args["nonbondedMethod"] = app.PME
        if "nonbondedCutoff" not in args:
            args["nonbondedCutoff"] = 0.9 * unit.nanometer
        if "constraints" not in args:
            args["constraints"] = None
        if "rigidWater" not in args:
            args["rigidWater"] = False

        if args["nonbondedMethod"] == "LJPME":
            args["nonbondedMethod"] = app.LJPME
        elif args["nonbondedMethod"] == "PME":
            args["nonbondedMethod"] = app.PME
        system = ff.createSystem(topology, **args)

        platform = mm.Platform.getPlatformByName(platform)
        platform_properties = properties

        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setUseDispersionCorrection(useDispersionCorrection)
                force.setUseSwitchingFunction(useSwitchingFunction)

        integ = mm.LangevinIntegrator(
            0 * unit.kelvin, 5 / unit.picosecond, 1.0 * unit.femtosecond
        )
        self.ctx = mm.Context(system, integ, platform, platform_properties)

    def calc_energy_frame(self, frame):
        self.ctx.setPositions(frame.openmm_positions(0))
        self.ctx.setPeriodicBoxVectors(*frame.openmm_boxes(0))
        # Rebuild virtual sites from their parent atoms. Trajectory files store
        # them with limited precision (xtc: 1e-3 nm), and with charged virtual
        # sites that rounding changes the energy frame by frame, so the
        # reference energies would no longer match the sampled Hamiltonian.
        # No-op for systems without virtual sites.
        self.ctx.computeVirtualSites()
        state = self.ctx.getState(getEnergy=True)
        vol = frame.unitcell_volumes[0]  # in nm^3
        ener = (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            + 0.06023 * vol * self._pressure
        )
        return ener


class Sample:
    def __init__(self, trajectory, from_state):
        self.trajectory = trajectory
        self.from_state = from_state
        self.energy_data = {}

    def generate_energy(self, state_list):
        for state in state_list:
            if state.name not in self.energy_data:
                self.energy_data[state.name] = np.array(
                    [state.calc_energy(self.trajectory)]
                )


class ReweightEstimator:
    def __init__(
        self,
        ref_energies,
        base_energies=None,
        volume=None,
        temperature=300.0,
        pressure=1.0,
    ):
        self.beta = 1.0 / temperature / 8.314 * 1000.0
        self.ref_energies = jnp.array(ref_energies)
        if base_energies is None:
            self.base_energies = jnp.zeros(ref_energies.shape)
        else:
            self.base_energies = jnp.array(base_energies)
        if volume is not None:
            self.pv = jnp.array(volume * pressure * 0.06023)
        else:
            self.pv = jnp.zeros(ref_energies.shape)

    def estimate_weight(self, uinit):
        unew = (uinit + self.base_energies + self.pv) * self.beta
        uref = (self.ref_energies + self.pv) * self.beta
        deltaU = unew - uref
        deltaU = deltaU - deltaU.max()
        weight = jnp.exp(-deltaU)
        weight = weight / weight.mean()
        return weight


class MBAREstimator:
    def __init__(self):
        self.samples = []
        self.states = []
        self._mbar = None
        self._umat = None
        self._nk = None
        self._full_samples = None
        self._input = None

    def add_sample(self, sample):
        self.samples.append(sample)

    def add_state(self, state):
        self.states.append(state)

    def remove_sample(self, name):
        init_num = len(self.samples)
        self.samples = [s for s in self.samples if s.from_state != name]
        final_num = len(self.samples)
        assert init_num > final_num

    def remove_state(self, name):
        init_num = len(self.states)
        self.states = [s for s in self.states if s.name != name]
        final_num = len(self.states)
        assert init_num > final_num
        self.remove_sample(name)

    def compute_energy_matrix(self):
        for sample in self.samples:
            sample.generate_energy(self.states)

    def _build_umat(self):
        nk_states = {state.name: 0 for state in self.states}
        for sample in self.samples:
            nk_states[sample.from_state] += sample.trajectory.n_frames
        nk_names = [k.name for k in self.states]
        nk = np.array([nk_states[k] for k in nk_states.keys()])
        umat = np.zeros((nk.shape[0], nk.sum()))
        istart = 0
        traj_merge = []
        for nk_name in nk_names:
            for sample in [s for s in self.samples if nk_name == s.from_state]:
                traj_merge.append(sample.trajectory)
                sample_frames = sample.trajectory.n_frames
                iend = istart + sample_frames
                for nnk, nk_name2 in enumerate(nk_names):
                    umat[nnk, istart:iend] = sample.energy_data[nk_name2]
                istart = iend
        return umat, nk, md.join(traj_merge)

    def optimize_mbar(self, initialize="BAR"):
        self.compute_energy_matrix()
        umat, nk, samples = self._build_umat()
        self._umat = umat
        self._nk = nk
        self._full_samples = samples
        self._input = None

        self._mbar = MBAR(self._umat, self._nk, initialize=initialize)
        self._umat_jax = jax.numpy.array(self._umat)
        self._free_energy_jax = jax.numpy.array(self._mbar.f_k)
        self._nk_jax = jax.numpy.array(nk)

    def estimate_weight(
        self, state, parameters=None, decompose=True, return_energy=True,
        return_input=False, direct=False
    ):
        if isinstance(state, TargetState) and direct:
            unew = state.calc_energy_input(*self._input, parameters=parameters)
        elif isinstance(state, TargetState) and return_input:
            unew, *self._input = state.calc_energy(self._full_samples, parameters, return_input=True)
            self._input = self._input[0]
        elif isinstance(state, TargetState):
            unew = state.calc_energy(self._full_samples, parameters)
        else:
            unew = state.calc_energy(self._full_samples)
        unew_max = unew.max()
        du_1 = self._free_energy_jax.reshape((-1, 1)) - self._umat_jax
        delta_u = du_1 + unew.reshape((1, -1)) - unew_max - du_1.min()
        cm = 1.0 / (
            jax.numpy.exp(delta_u) * jax.numpy.array(self._nk).reshape((-1, 1))
        ).sum(axis=0)
        weight = cm / cm.sum()
        if return_energy:
            return weight, unew
        return weight

    def _estimate_weight_numpy(self, unew_npy, return_cn=False):
        unew_mean = unew_npy.mean()
        du_1 = self._mbar.f_k.reshape((-1, 1)) - self._umat
        delta_u = du_1 + unew_npy.reshape((1, -1)) - unew_mean - du_1.mean()
        cn = 1.0 / (np.exp(delta_u) * self._nk.reshape((-1, 1))).sum(axis=0)
        weight = cn / cn.sum()
        if return_cn:
            return weight, cn
        else:
            return weight

    def _computeCovar(self, W, N_k):
        K, N = W.shape
        Ndiag = np.diag(N_k)
        I = np.identity(K, dtype=np.float64)

        S2, V = np.linalg.eigh(W @ W.T)
        S2[np.where(S2 < 0.0)] = 0.0
        Sigma = np.diag(np.sqrt(S2))

        # Compute covariance
        Theta = (
            V
            @ Sigma
            @ np.linalg.pinv(I - Sigma @ V.T @ Ndiag @ V @ Sigma, rcond=1e-10)
            @ Sigma
            @ V.T
        )
        return Theta

    def estimate_effective_sample(self, unew, decompose=False):
        wnew, cn = self._estimate_weight_numpy(unew, return_cn=True)
        eff_samples = 1.0 / (wnew**2).sum()
        if decompose:
            state_effect = {}
            argsort = np.argsort(wnew)[::-1][: int(eff_samples)]
            for nstate in range(len(self.states)):
                istart = self._nk[:nstate].sum()
                iend = istart + self._nk[nstate]
                state_effect[self.states[nstate].name] = (
                    (argsort > istart) & (argsort < iend)
                ).sum()
            state_effect["Total"] = eff_samples
            return state_effect
        return eff_samples

    def _estimate_free_energy(self, unew):
        a = self._free_energy_jax - self._umat_jax.T
        # log(sum(n_k*exp(a)))
        a_max = a.max(axis=1, keepdims=True)
        log_denominator_n = jnp.log(
            (self._nk_jax.reshape((1, -1)) * jnp.exp(a - a_max)).sum(axis=1)
        ) + a_max.reshape((-1,))
        a2 = -unew - log_denominator_n
        # log(sum(exp(a2)))
        a2_max = a2.max()
        f_new = -jnp.log(jnp.sum(jnp.exp(a2 - a2_max))) - a2_max
        return f_new

    def estimate_free_energy_difference(
        self,
        target_state,
        ref_state,
        target_parameters=None,
        ref_parameters=None,
        decompose=True,
        return_energy=False,
    ):
        # compute F_target - F_ref
        if isinstance(ref_state, TargetState):
            u_ref = ref_state.calc_energy(self._full_samples, ref_parameters)
        else:
            u_ref = ref_state.calc_energy(self._full_samples)
        if isinstance(target_state, TargetState):
            u_target = target_state.calc_energy(self._full_samples, target_parameters)
        else:
            u_target = target_state.calc_energy(self._full_samples)
        f_ref = self._estimate_free_energy(u_ref)
        f_target = self._estimate_free_energy(u_target)
        if return_energy:
            return f_target - f_ref, u_target, u_ref
        return f_target - f_ref
