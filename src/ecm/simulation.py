from tissue_simulation_toolkit.ecm.ecm import (
        AngleCstTypes, AngleCsts, BondTypes, Bonds, MDState, ParticleType,
        Particles)
from tissue_simulation_toolkit.ecm.cell_ecm_interactions import (
        CellECMInteractions, ChangeTypeInArea, MoveAdhesionParticles,UpdateMembraneParticles)
from tissue_simulation_toolkit.ecm.ecm_boundary_state import (
        ECMBoundaryState, SparseParticles, SparseBondTypes, SparseBonds,
        SparseAngleCstTypes, SparseAngleCsts, SparseForceField)
from tissue_simulation_toolkit.ecm.parameters import EvolutionParameters
from tissue_simulation_toolkit.util.mpiwrap import CommWorld

import hoomd
import hoomd.md
from hoomd import Snapshot
from hoomd.data import LocalSnapshot
import numpy as np
import numpy.typing as npt

from dataclasses import dataclass, field
import logging
from random import random
from time import monotonic_ns
from typing import cast, List, Optional, Set
import re


# This doesn't appear to be exported by hoomd, but we need it to determine
# which particles we have on a given MPI process.
_HOOMD_NOT_LOCAL = 4294967295


_logger = logging.getLogger(__name__)


def int_set_to_array(s: Set[int]) -> npt.NDArray[np.int32]:
    """Convert a Python set of integers to a 1D numpy array."""
    return np.fromiter(s, np.int32, len(s))


def int_array_to_set(a: npt.NDArray[np.int32]) -> Set[int]:
    """Convert a numpy array of ints to a Python set.

    This flattens arrays with more than one dimension.
    """
    if not a.shape:
        return set()
    return set(map(int, a.flat))

def cpm2md_mapping(position_array,scale: Optional[float] = 1.0, shift: Optional[npt.NDArray[np.float32]] = np.zeros((3,1),dtype=np.float32)) -> npt.NDArray[np.float32]:
    """The CPM code and the MD simulations may use different scales and origines
    This function maps the cpm positions into md positions.
    """
    return position_array*scale + shift

def md2cpm_mapping(position_array,scale: Optional[float] = 1.0, shift: Optional[npt.NDArray[np.float32]] = np.zeros((3,1),dtype=np.float32)) -> np.int32:
    """The CPM code and the MD simulations may use different scales and origines
    This function maps the md positions into cpm positions.
    """
    return np.int32(np.round((position_array - shift)/scale))

class Boundary:
    """Lists of ids of all the objects in the ECM boundary

    This is a helper class for Simulation. It contains CPU-side lists of the
    ids of particles, bonds and angle constraints in the boundary, so that we
    can easily find those when we need to send the boundary state.

    Attributes:
        par_ids: Set of particle ids of particles in the boundary
        bond_ids: Set of bond ids of bonds in the boundary
        angle_cst_ids: Set of angle constraint ids of angle constraints
                in the boundary
    """
    def __init__(self, comm: CommWorld, snapshot: LocalSnapshot) -> None:
        """Create a Boundary from the current hoomd state

        Args:
            comm: MPI communicator to use
            snapshot: A snapshot of the current hoomd state to init from
        """
        self._comm = comm
        self.reinit(snapshot)

    def reinit(self, snapshot: LocalSnapshot) -> None:
        """Resets this index to match the given snapshot

        Args:
            snapshot: A snapshot of the current hoomd state to init from
        """
        self.par_ids: Set[int] = set()
        self.bond_ids: Set[int] = set()
        self.angle_cst_ids: Set[int] = set()
        self.add_adhesions(snapshot)


    def add_adhesions(
            self, snapshot: LocalSnapshot, par_ids: Optional[npt.ArrayLike] = None
            ) -> None:
        """Add new adhesions to the boundary

        This will add the given particle to the boundary, and look up all
        particles it shares a bond or angle constraint with and add those
        bonds, angles and particles too, if needed.

        If par_ids is not given, all current adhesion-type particles will
        be looked up in the state and added.

        Args:
            snapshot: State of the simulation
            par_ids: ids of the new adhesion particles
        """
        if par_ids is None:
            par_ids = snapshot.particles.tag[
                    snapshot.particles.typeid == ParticleType.adhesion.value]

        new_par_ids = int_array_to_set(np.array(par_ids))
        new_bond_ids = set()
        new_angle_cst_ids = set()

        matches = np.isin(snapshot.bonds.group[:, 0], par_ids)
        new_bond_ids.update(snapshot.bonds.tag[matches])
        new_par_ids.update(snapshot.bonds.group[matches, 1])

        matches = np.isin(snapshot.bonds.group[:, 1], par_ids)
        new_bond_ids.update(snapshot.bonds.tag[matches])
        new_par_ids.update(snapshot.bonds.group[matches, 0])

        matches = np.isin(snapshot.angles.group[:, 0], par_ids)
        new_angle_cst_ids.update(snapshot.angles.tag[matches])
        new_par_ids.update(int_array_to_set(snapshot.angles.group[matches, 1:3]))

        matches = np.isin(snapshot.angles.group[:, 1], par_ids)
        new_angle_cst_ids.update(snapshot.angles.tag[matches])
        new_par_ids.update(snapshot.angles.group[matches, 0])
        new_par_ids.update(snapshot.angles.group[matches, 2])

        matches = np.isin(snapshot.angles.group[:, 2], par_ids)
        new_angle_cst_ids.update(snapshot.angles.tag[matches])
        new_par_ids.update(int_array_to_set(snapshot.angles.group[matches, 0:3]))

        all_new_par_ids = self._comm.allgather(new_par_ids)
        all_new_bond_ids = self._comm.allgather(new_bond_ids)
        all_new_angle_cst_ids = self._comm.allgather(new_angle_cst_ids)

        self.par_ids.update(*all_new_par_ids)
        self.bond_ids.update(*all_new_bond_ids)
        self.angle_cst_ids.update(*all_new_angle_cst_ids)

    def remove_adhesions(
            self, snapshot: LocalSnapshot, par_ids: Optional[npt.ArrayLike] = None
            ) -> None:
        """Remove adhesions from the boundary

        Not implemented yet

        Args:
            snapshot: State of the simulation
            par_ids: 1D array of ids of the particles to remove
        """
        # note: we'll probably need to refcount non-adhesion particles to make
        # this work. See collections.Counter
        raise NotImplementedError()


class Simulation:
    """Simulates the ECM using hoomd."""
    def __init__(
            self, par: EvolutionParameters, ecm: MDState) -> None:
        """Create an ECMSimulation.

        Args:
            par: Simulation parameters
            ecm: ECM to initialise from
        """
        if par.md_use_gpu:
            self.device = hoomd.device.GPU()
        else:
            self.device = hoomd.device.CPU()

        self._sim = hoomd.Simulation(device=self.device, seed=par.md_seed)
        self._comm = CommWorld()

        # Setting the number of dimensional of the simulation box
        if par.network_type != "3D":
            self._ndim = 2
        else:
            self._ndim = 3

        snapshot = hoomd.Snapshot()

        # Set up box
        if par.periodic_network:
            box_x = par.box_size_x
            box_y = par.box_size_y
        else:
            box_offset = 4
            safety_margin = par.contour_length
            box_x = par.box_size_x + box_offset * par.contour_length + safety_margin
            box_y = par.box_size_y + box_offset * par.contour_length + safety_margin
        # TODO: Probably it is best to put the box size the same as the input file so that new users do not get confused 
        # and add a margin that is zero if not specified in the parameters.
        if self._ndim == 3:
            box_z = box_y
            snapshot.configuration.box = [box_x, box_y, box_z, 0.0, 0.0, 0.0]
        else:
            snapshot.configuration.box = [box_x, box_y, 0.0, 0.0, 0.0, 0.0]

        # TODO: Probably it is good idea to decide a default random value for the offset in the parameters
        # and adjust it if a specific value is provided in the settings.
        if self._ndim != 3:
            # Our standard coordinate ranges are [0, box_size_x] and [0, box_size_y]
            # Hoomd wants everything centered at the origin. Add this to get from
            # standard to hoomd coordinates, subtract it to go from hoomd to standard.
            self._pos_offset = np.array([
                -par.box_size_x / 2.0, -par.box_size_y / 2.0])
        else:
            self._pos_offset = np.array([0,0,0])

        # Set up initial types
        if self.device.communicator.rank == 0:
            snapshot.particles.types = [pt.name for pt in ParticleType]

            snapshot.bonds.types = [str(i) for i in range(len(ecm.bond_types.k))]
            snapshot.angles.types = [str(i) for i in range(len(ecm.angle_cst_types.k))]

        self._sim.create_state_from_snapshot(snapshot)

        # Set up integrator
        free_only = hoomd.filter.Type(['free'])
        if par.integrator.lower() == "brownian dynamics":
            self._integrator = hoomd.md.Integrator(par.md_dt)
            integration_method = hoomd.md.methods.Brownian(free_only, kT=par.md_kT)
            integration_method.gamma['free'] = par.viscosity
            self._integrator.methods.append(integration_method)
            self._sim_type = "Brownian dynamics"
        elif par.integrator.lower() == "energy minimization":
            fire = hoomd.md.minimize.FIRE(dt=par.md_dt,force_tol=par.force_tol,angmom_tol=par.angmom_tol,energy_tol=par.energy_tol)
            fire.methods.append(hoomd.md.methods.ConstantVolume(filter=free_only))
            self._integrator=fire
            self._sim_type = "Energy minimization"
        elif par.integrator.lower() == "overdamped":
            self._integrator = hoomd.md.Integrator(par.md_dt)
            integration_method = hoomd.md.methods.OverdampedViscous(free_only)
            integration_method.gamma['free'] = par.viscosity
            self._integrator.methods.append(integration_method)
            self._sim_type = "Overdamped"
        else:
            raise RuntimeError(f'Invalid integrator! It can take values "brownian dynamics", "energy minimization" or "overdamped".')
            

        self._sim.operations.integrator = self._integrator
       
        filter_updater = hoomd.update.FilterUpdater(
             trigger=1, # Periodic, might also work with par.md_its but that should be tested.
             filters=[free_only]
         )
        self._sim.operations.updaters.append(filter_updater) 

        self._dt = par.md_dt
        self._its = par.md_its

        if par.volume_exclusion_enabled:
            self._potential_VE = self.sparse_volume_exclusion_potential(par.volume_exclusion_potentials)
            self._act_threshold = par.active_membrane_threshold

        # Load particles, bonds and angle constraints and init boundary
        self._set_state_from_ecm(ecm)
        with self._sim.state.cpu_local_snapshot as snapshot:
            self._boundary = Boundary(self._comm, snapshot)

        if par.volume_exclusion_enabled:
            self._max_reserved = self._get_reserved_particles()

    def reset_convergence(self) -> None:
        self._sim.operations.integrator = None
        self._sim.operations.integrator = self._integrator

    def get_state(self) -> Optional[MDState]:
        """Get the whole state of the MD system as an ECM

        When running under MPI, this returns the state only for rank 0, on
        other ranks None is returned.
        """
        ndim = self._ndim
        ta = monotonic_ns()
        with self._sim.state.cpu_local_snapshot as snapshot:
            # Note that Gatherv may improve performance here, if it works
            # These contain lists of arrays, one array per MPI process
            l_par_tag = self._comm.gather(np.array(snapshot.particles.tag))
            l_par_pos = self._comm.gather(
                    snapshot.particles.position[:, :ndim] - self._pos_offset)
            l_par_typeid = self._comm.gather(np.array(snapshot.particles.typeid))

            l_bonds_group = self._comm.gather(np.array(snapshot.bonds.group))
            l_bonds_typeid = self._comm.gather(np.array(snapshot.bonds.typeid))

            l_angles_group = self._comm.gather(np.array(snapshot.angles.group))
            l_angles_typeid = self._comm.gather(np.array(snapshot.angles.typeid))

        if self.device.communicator.rank == 0:
            # These are not None on the root rank, and now mypy knows that too
            assert l_par_tag is not None
            assert l_par_pos is not None
            assert l_par_typeid is not None
            assert l_bonds_group is not None
            assert l_bonds_typeid is not None
            assert l_angles_group is not None
            assert l_angles_typeid is not None

            n_par = sum([len(x) for x in l_par_tag])
            par_pos = np.zeros((n_par, ndim))
            for pars, tags in zip(l_par_pos, l_par_tag):
                np.put_along_axis(par_pos, tags.reshape((len(tags), 1)), pars, 0)

            par_typeid = np.zeros((n_par,), dtype=np.int32)
            for tids, tags in zip(l_par_typeid, l_par_tag):
                np.put_along_axis(par_typeid, tags, tids, 0)

            particles = Particles(par_pos, par_typeid)

            r0 = np.array([
                self._bond_force.params[bt]['r0']
                for bt in sorted(self._bond_force.params.keys(), key=int)],
                dtype=np.float64)
            k = np.array([
                self._bond_force.params[bt]['k']
                for bt in sorted(self._bond_force.params.keys(), key=int)],
                dtype=np.float64)
            bond_types = BondTypes(r0, k)

            bonds_group = np.concatenate(l_bonds_group)
            bonds_typeid = np.concatenate(l_bonds_typeid)
            bonds = Bonds(bonds_group, bonds_typeid)

            t0 = np.array([
                self._angle_cst_force.params[act]['t0']
                for act in sorted(self._angle_cst_force.params.keys(), key=int)],
                dtype=np.float64)
            k = np.array([
                self._angle_cst_force.params[act]['k']
                for act in sorted(self._angle_cst_force.params.keys(), key=int)],
                dtype=np.float64)
            angle_cst_types = AngleCstTypes(t0, k)

            angles_group = np.concatenate(l_angles_group)
            angles_typeid = np.concatenate(l_angles_typeid)
            angle_csts = AngleCsts(angles_group, angles_typeid)

            result = MDState(
                    particles, bond_types, bonds, angle_cst_types, angle_csts)
            tb = monotonic_ns()
            _logger.debug(f'get_state took {(tb - ta) * 1e-6} ms')
            return result

        return None

    def get_boundary_state(self) -> Optional[ECMBoundaryState]:
        """Get the state of the ECM boundary

        When running under MPI, this returns the state only for rank 0, on
        other ranks None is returned.
        """
        ta = monotonic_ns()
        bnd_par_ids = int_set_to_array(self._boundary.par_ids)
        bnd_bond_ids = int_set_to_array(self._boundary.bond_ids)
        bnd_angle_cst_ids = int_set_to_array(self._boundary.angle_cst_ids)
        ndim = self._ndim
        membrane_typeid = ParticleType.membrane.value
        active_mem_typeid = ParticleType.active_mem.value

        with self._sim.state.cpu_local_snapshot as snapshot:
            indices = snapshot.particles.rtag[bnd_par_ids]
            local_indices = indices[indices != _HOOMD_NOT_LOCAL]
            n_local_par = snapshot.particles.tag.shape[0]
            non_ghost_indices = local_indices[local_indices < n_local_par]

            local_par_ids = snapshot.particles.tag[non_ghost_indices]
            local_par_pos = snapshot.particles.position[non_ghost_indices, :ndim]
            if len(local_par_pos) > 0:
                local_par_pos -= self._pos_offset
            local_type_ids = snapshot.particles.typeid[non_ghost_indices]

            local_mem_ids = [id for id in range(snapshot.particles.typeid.shape[0]) \
                             if (t := snapshot.particles.typeid[id]) == membrane_typeid or t == active_mem_typeid]
            non_zero_force_ids = [id for id  in local_mem_ids if snapshot.particles.net_force[id, :].any()]
            local_mem_force = snapshot.particles.net_force[non_zero_force_ids, :ndim]
            local_mem_pixel = np.array(md2cpm_mapping(snapshot.particles.position[non_zero_force_ids, :ndim],shift=self._pos_offset))

            # check if there are multiple beads that are mapped to the same pixel
            unique_local_mem_pixel,inverse_indices = np.unique(local_mem_pixel, axis=0,return_inverse=True)
            if len(unique_local_mem_pixel)<len(local_mem_pixel):
                # Sum the net forces of the beads that are mapped to the same pixel
                summed_forces = np.zeros((len(unique_local_mem_pixel), local_mem_force.shape[1]))
                for i in range(len(unique_local_mem_pixel)):
                    summed_forces[i] = local_mem_force[inverse_indices == i].sum(axis=0)
                local_mem_force = unique_local_mem_pixel
                local_mem_force = summed_forces

            par_ids_list = self._comm.gather(local_par_ids)
            par_pos_list = self._comm.gather(local_par_pos)
            par_type_list = self._comm.gather(local_type_ids)
            mem_force_list = self._comm.gather(local_mem_force)
            mem_pixel_list = self._comm.gather(local_mem_pixel)

            indices = snapshot.bonds.rtag[bnd_bond_ids]
            local_indices = indices[indices != _HOOMD_NOT_LOCAL]
            local_bond_ids = snapshot.bonds.tag[local_indices]
            local_bond_groups = snapshot.bonds.group[local_indices]
            local_bond_typeids = snapshot.bonds.typeid[local_indices]

            bond_ids_list = self._comm.gather(local_bond_ids)
            bond_groups_list = self._comm.gather(local_bond_groups)
            bond_typeid_list = self._comm.gather(local_bond_typeids)

            indices = snapshot.angles.rtag[bnd_angle_cst_ids]
            local_indices = indices[indices != _HOOMD_NOT_LOCAL]
            local_angle_cst_ids = snapshot.angles.tag[local_indices]
            local_angle_cst_groups = snapshot.angles.group[local_indices]
            local_angle_cst_types = snapshot.angles.typeid[local_indices]

            angle_cst_ids_list = self._comm.gather(local_angle_cst_ids)
            angle_cst_groups_list = self._comm.gather(local_angle_cst_groups)
            angle_cst_typeids_list = self._comm.gather(local_angle_cst_types)

            # If the volume exclusion is enabled, we collect the non-adhering beads
            # that are close to the membrane beads. We ignore the first step
            # since the neighbor list is not yet built.
            if hasattr(self,"_potential_VE"):
                non_adh_par_ids, par_positions, par_types, bond_ids, bond_pairs, bond_typeids = \
                        self.collect_non_adhering_beads(local_mem_ids,snapshot,thickness=1.0)
                if par_ids_list is not None:
                    par_ids_list.append(int_set_to_array(non_adh_par_ids))
                    par_pos_list.append(par_positions)
                    par_type_list.append(par_types)
                    bond_ids_list.append(bond_ids)
                    bond_groups_list.append(bond_pairs)
                    bond_typeid_list.append(bond_typeids)
                elif len(non_adh_par_ids)>0:
                    par_ids_list=int_set_to_array(non_adh_par_ids)
                    par_pos_list=par_positions
                    par_type_list=par_types
                    bond_ids_list=bond_ids
                    bond_groups_list=bond_pairs
                    bond_typeid_list=bond_typeids

        if self.device.communicator.rank == 0:
            assert par_ids_list is not None
            assert par_pos_list is not None
            assert par_type_list is not None

            assert bond_ids_list is not None
            assert bond_groups_list is not None
            assert bond_typeid_list is not None

            assert angle_cst_ids_list is not None
            assert angle_cst_groups_list is not None
            assert angle_cst_typeids_list is not None

            par_ids = np.concatenate(par_ids_list, dtype=np.int32)
            par_pos = np.concatenate(par_pos_list, dtype=np.float64)
            par_type = np.concatenate(par_type_list, dtype=np.int32)

            bonds_ids = np.concatenate(bond_ids_list, dtype=np.int32)
            bonds_groups = np.concatenate(bond_groups_list, dtype=np.int32)
            bonds_typeids = np.concatenate(bond_typeid_list, dtype=np.int32)

            bond_types_ids = np.unique(bonds_typeids)
            bond_types_r0 = np.array([
                self._bond_force_cache[i][1]
                for i in bond_types_ids], dtype=np.float64)
            bond_types_k = np.array([
                self._bond_force_cache[i][0]
                for i in bond_types_ids], dtype=np.float64)

            angle_csts_ids = np.concatenate(angle_cst_ids_list, dtype=np.int32)
            angle_csts_groups = np.concatenate(angle_cst_groups_list, dtype=np.int32)
            angle_csts_typeids = np.concatenate(angle_cst_typeids_list, dtype=np.int32)

            angle_cst_types_ids = np.unique(angle_csts_typeids)
            angle_cst_types_t0 = np.array([
                self._angle_cst_force_cache[i][1]
                for i in angle_csts_typeids], dtype=np.float64)
            angle_cst_types_k = np.array([
                self._angle_cst_force_cache[i][0]
                for i in angle_csts_typeids], dtype=np.float64)

            mem_pixels = np.concatenate(mem_pixel_list,dtype=np.int32)  # type: ignore [arg-type]
            mem_forces= np.concatenate(mem_force_list,dtype=np.float64) # type: ignore [arg-type]

            result = ECMBoundaryState(
                    SparseParticles(par_ids, par_pos, par_type),
                    SparseBondTypes(bond_types_ids, bond_types_r0, bond_types_k),
                    SparseBonds(bonds_ids, bonds_groups, bonds_typeids),
                    SparseAngleCstTypes(
                        angle_cst_types_ids, angle_cst_types_t0, angle_cst_types_k),
                    SparseAngleCsts(
                        angle_csts_ids, angle_csts_groups, angle_csts_typeids),
                    SparseForceField(mem_pixels,mem_forces))

            tb = monotonic_ns()
            _logger.debug(f'get_boundary_state took {(tb - ta) * 1e-6} ms')
            return result

        return None

    def collect_non_adhering_beads(self,mem_ids,snapshot,thickness = np.inf ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """Collect non-adhering fiber beads close to membrane beads
        This is done by checking the neighbor list and identifying a set of free
        beads that are neighbors to membrane beads. This set is then extended to beads
        that bonded to these free beads. The function returns the ids of these beads, 
        """
        neighbour_particles : set[int]= set()
        particle_tags : set[int]= set()
        par_positions : npt.NDArray[np.float32] = np.zeros((0,self._ndim),dtype=np.float32)
        par_types : npt.NDArray[np.int32] = np.zeros((0,),dtype=np.int32)
        bond_ids : npt.NDArray[np.int32] = np.zeros((0,),dtype=np.int32)
        bond_pairs : npt.NDArray[np.int32] = np.zeros((0,2),dtype=np.int32)
        bond_typeids : npt.NDArray[np.int32] = np.zeros((0,),dtype=np.int32)

        if self._sim.timestep>0:
            # Get the neighbor list. This is done based on the first force object.
            for force_obj in self._integrator.forces:
                if hasattr(force_obj, 'nlist'):
                    neighbor_list = force_obj.nlist
                    break

            # Pre‑load the global typeid array
            typeid = snapshot.particles.typeid
            free_val = ParticleType.free.value
            local_N_pars=typeid.shape[0]

            # Writing the while matrix at time=0
            #if not (typeid == memb_val).any():
            if self._sim.timestep < 3e4:
                _logger.info(f'starting non-adhering readout')
                mask = snapshot.particles.typeid[:] == free_val

                if not np.isinf(thickness):
                    z_mask = np.abs(snapshot.particles.position[:, 2]) <= thickness
                    mask = mask & z_mask

                particle_tags = snapshot.particles.tag[mask]
                particle_tags = int_set_to_array(particle_tags)

                particle_ids = snapshot.particles.rtag[particle_tags]
                particle_ids = particle_ids[particle_ids<local_N_pars] # dropping ghost particles

                # Getting bond pairs and bead positions
                particle_tags_set = set(particle_tags)

                bond_pairs_all = np.array(snapshot.bonds.group[:], dtype=np.int32)

                mask = np.isin(bond_pairs_all[:, 0], particle_tags) & \
                                np.isin(bond_pairs_all[:, 1], particle_tags)

                bond_pairs = bond_pairs_all[mask]
                par_positions = snapshot.particles.position[particle_ids, :self._ndim]

            elif neighbor_list is not None:

                with neighbor_list.cpu_local_nlist_arrays as arrays:

                    # Convert helper arrays to plain NumPy views for fast slicing
                    head = arrays.head_list
                    nneigh = arrays.n_neigh
                    nlist = arrays.nlist

                    # Vectorised iteration over membrane ids
                    for mem_id in mem_ids:
                        nn = nneigh[mem_id]
                        if nn == 0:
                            continue
                        start = head[mem_id]
                        neigh_indices = nlist[start : start + nn]
                        # removing ghost neighbours from the list
                        # TODO: Check if these ghost neighbours are from a different core?
                        neigh_indices = neigh_indices[neigh_indices<local_N_pars]
                        # Boolean mask of neighbours that are type "free"
                        mask = typeid[neigh_indices] == free_val

                        if not np.isinf(thickness):
                            z_mask = np.abs(snapshot.particles.position[neigh_indices, 2]) <= thickness
                            mask = mask & z_mask

                        if np.any(mask):
                            neighbour_particles.update(neigh_indices[mask])
                neighbour_particles = int_set_to_array(neighbour_particles)

                # Get the tags of the free particles that are neighbours to the membrane beads
                neighbour_tags = snapshot.particles.tag[neighbour_particles]

                # Get the bonds of the free particles in a boolean mask
                matches = np.isin(snapshot.bonds.group[:, 0], neighbour_tags)
                matches |= np.isin(snapshot.bonds.group[:, 1], neighbour_tags)

                # Get the ids of the free particles that are included in the bonds
                particle_tags.update(snapshot.bonds.group[matches, 1])
                particle_tags.update(snapshot.bonds.group[matches, 0])
                particle_tags = int_set_to_array(particle_tags)

                particle_ids = snapshot.particles.rtag[particle_tags]
                particle_ids = particle_ids[particle_ids<local_N_pars] # dropping ghost particles 

                # Getting bond pairs and bead positions
                bond_pairs = snapshot.bonds.group[matches]
                par_positions = snapshot.particles.position[particle_ids, :self._ndim]

            par_types = np.full((len(par_positions),), free_val)
            
            # A series of numbers are added as bond ids and type ids since they are not used later.
            # This might need revision in a parallel implementation.
            bond_ids = np.arange(len(bond_pairs),dtype=np.int32)
            bond_typeids = np.full((len(bond_pairs),), 0, dtype=np.int32)

        return particle_tags, par_positions, par_types, bond_ids, bond_pairs, bond_typeids
    
    def apply_interactions(self, interactions: CellECMInteractions) -> None:
        """Process interaction requests from cells

        Args:
            interactions: Description of the desired interactions
        """

        # update the maxumum number of reserved beads if the volume exclusion is enabled.
        if hasattr(self,"_potential_VE"):
            self._max_reserved = self._get_reserved_particles()
        
        with self._sim.state.cpu_local_snapshot as snapshot:
            self._apply_particle_type_changes(
                    interactions.change_type_in_area, snapshot)
            # TODO: interactions.add_adhesion_particles
            self._apply_adhesion_particle_moves(
                    interactions.move_adhesion_particles, snapshot)
            # TODO: interactions.remove_adhesion_particles
            # updating membrane particles if volume exclusion is enabled.
            if hasattr(self,"_max_reserved"):
                self._update_membrane_particles(
                        interactions.update_membrane_particles,snapshot)

    def _extract_edge_positions(self,ump_pos):
        """Extract the edge positions from the membrane pixel positions.
        """
        # Convert to set for O(1) lookups
        pos_set = {tuple(p) for p in ump_pos}

        # 8-connected neighbor offsets
        neighbors8 = [(-1,-1), (-1,0), (-1,1),
                    (0,-1),          (0,1),
                    (1,-1),  (1,0),  (1,1)]

        # Extract edge pixels
        edge_pos = [
            [x, y]
            for (x, y) in pos_set
            if any((x+dx, y+dy) not in pos_set for dx, dy in neighbors8)
        ]
        return edge_pos

    def _update_membrane_particles(
            self, update_membrane_particles: UpdateMembraneParticles, snapshot: LocalSnapshot
            ) -> None:
        """Updates the position of membrane particles based on the location of pixels in
        update_membrane_particles. Unused particles are reverted back into excluded type.

        Args:
            update_membrane_particles: Description of the requested move
            snapshot: Local State of the simulation
        """

        ump_pos = update_membrane_particles.par_pos
        ump_act = update_membrane_particles.act_value
        
        membrane_typeid = ParticleType.membrane.value
        active_mem_typeid = ParticleType.active_mem.value
        excluded_typeid = ParticleType.excluded.value
        N_ump = len(ump_pos)
        N_act = len(ump_act)

        if self._ndim == 2:
            # Checking if sufficient number of reserved particles are present
            if np.sum(self._max_reserved) < N_ump:
                raise RuntimeError("No reserved particle found to be assigned as a membrane particle. This may be resolved by increasing the value of max_membrane_beads.")

            i_ump = 0 # a counter for membrane particles

            # Assigning different pixels to each core to avoid different cores doing the same thing
            core_id_shift=int(np.sum(self._max_reserved[0:self.device.communicator.rank]))

            # deciding the type of membrane particle (active_mem or membrane)
            act_threshold = self._act_threshold
            if (N_act ==0 or ump_act[i_ump+core_id_shift] <= act_threshold): # defaulting to membrane when no act value is given.
                new_typeid = membrane_typeid
            else:
                new_typeid = active_mem_typeid

            for i in range(snapshot.particles.typeid.shape[0]):
                particle_type = snapshot.particles.typeid[i]
                # Look only at membrane or excluded particle types
                if particle_type == membrane_typeid or particle_type == active_mem_typeid or particle_type == excluded_typeid:
                    if i_ump < N_ump-core_id_shift:
                        # Set the position and change the particle type to membrane.
                        snapshot.particles.typeid[i] = new_typeid
                        snapshot.particles.position[i, :2] = cpm2md_mapping(ump_pos[i_ump+core_id_shift],shift=self._pos_offset)
                        i_ump += 1

                        # deciding the type of membrane particle (active_mem or membrane) for the next assignment
                        if (N_act ==0 or i_ump < N_ump-core_id_shift and ump_act[i_ump+core_id_shift] <= act_threshold):
                            new_typeid = membrane_typeid
                        else:
                            new_typeid = active_mem_typeid

                    elif particle_type == membrane_typeid or particle_type == active_mem_typeid:
                        # Revert the remaining particles back into excluded type
                        snapshot.particles.typeid[i] = excluded_typeid
            _logger.info(f'{i_ump} membrane particles have been utilized.')

        elif self._ndim == 3:
            # Checking if sufficient number of reserved particles are present
            n_edge = 0
            n_surface = N_ump
            edge_pixels=self._extract_edge_positions(ump_pos)
            n_edge = len(edge_pixels)
            n_mid_layer = 3
            if np.sum(self._max_reserved) < 2*n_surface+n_edge*n_mid_layer:
                raise RuntimeError("No reserved particle found to be assigned as a membrane particle. This may be resolved by increasing the value of max_membrane_beads.")

            i_ump = 0 # a counter for membrane particles
            z_shift = np.array([0.0, 0.0, 0.5]) # shift for the layers

            # Assigning different pixels to each core to avoid different cores doing the same thing
            core_id_shift=int(np.sum(self._max_reserved[0:self.device.communicator.rank]))
            # TODO: Make the pos_offset a parameter (?)
            pos_offset=np.array([-250,-250,0])

            for i in range(snapshot.particles.typeid.shape[0]):
                # Look only at membrane or excluded particle types
                if snapshot.particles.typeid[i] == ParticleType.membrane.value or snapshot.particles.typeid[i] == ParticleType.excluded.value:
                    if i_ump < n_surface-core_id_shift: # top layer
                        # Set the position and change the particle type to membrane.
                        snapshot.particles.typeid[i] = ParticleType.membrane.value
                        snapshot.particles.position[i, :3] = cpm2md_mapping(np.append(ump_pos[i_ump+core_id_shift],0),shift=pos_offset+z_shift)
                        i_ump += 1
                    elif i_ump < 2*n_surface-core_id_shift: # bottom layer
                        # Set the position and change the particle type to membrane.
                        snapshot.particles.typeid[i] = ParticleType.membrane.value
                        snapshot.particles.position[i, :3] = cpm2md_mapping(np.append(ump_pos[i_ump-n_surface+core_id_shift],0),shift=pos_offset-z_shift)
                        i_ump += 1
                    elif i_ump < 2*n_surface+n_edge*n_mid_layer-core_id_shift: # middle layers
                        i_layer = (i_ump-2*n_surface)//n_edge
                        edge_id = (i_ump-2*n_surface)%n_edge
                        shift = (-i_layer + n_mid_layer-2)/(n_mid_layer-1)*z_shift
                        snapshot.particles.typeid[i] = ParticleType.membrane.value
                        snapshot.particles.position[i, :3] = cpm2md_mapping(np.append(edge_pixels[edge_id],0),shift=pos_offset+shift)
                        i_ump += 1
                    elif snapshot.particles.typeid[i] == ParticleType.membrane.value:
                        # Revert the remaining particles back into excluded type
                        snapshot.particles.typeid[i] = ParticleType.excluded.value
            _logger.info(f'{i_ump} membrane particles have been utilized.')
                    
    def _get_reserved_particles(self):
        n_reserved = 0
        membrane_id = ParticleType.membrane.value
        active_mem_id = ParticleType.active_mem.value
        excluded_id = ParticleType.excluded.value
        with self._sim.state.cpu_local_snapshot as snapshot:
            for i_par in range(snapshot.particles.typeid.shape[0]):
                particle_type = snapshot.particles.typeid[i_par]
                if particle_type == membrane_id or particle_type == active_mem_id or particle_type == excluded_id:
                    n_reserved += 1
        n_reserved_per_core=self._comm.allgather(n_reserved)
        _logger.info(f'{np.sum(n_reserved_per_core)} reserved beads.')
        return n_reserved_per_core
        
    def _apply_particle_type_changes(
            self, change_type_in_area: ChangeTypeInArea, snapshot: LocalSnapshot
            ) -> None:
        """Change type of n particles in a given area

        Args:
            change_type_in_area: Description of the requested change
        """
        ndim = self._ndim
        ta = monotonic_ns()
        if len(change_type_in_area.change_area) == 0:
            return

        # Find all particles in the change area
        from_type_id = change_type_in_area.from_type.value
        change_zone = {(x[0], x[1]) for x in change_type_in_area.change_area}

        potential_changes = list()
        for i in range(snapshot.particles.typeid.shape[0]):
            if snapshot.particles.typeid[i] == from_type_id:
                par_pos = snapshot.particles.position[i, :ndim] - self._pos_offset
                pixel_pos = tuple(map(int, np.floor(par_pos)))
                if pixel_pos in change_zone:
                    potential_changes.append(snapshot.particles.tag[i])

        all_potential_changes = self._comm.allgather(potential_changes)
        potential_changes = [par_id for l in all_potential_changes for par_id in l]

        if len(potential_changes) < change_type_in_area.num_particles:
            raise RuntimeError(
                    'There are not enough particles in the adhesion zone to'
                    ' create the requested number of adhesions. Please increase'
                    ' adhesion_zone_radius, decrease num_initial_adhesions, or'
                    ' provide an ECM with higher particle density.')

        # Randomly select the required number of particles
        selected_changes = list()
        if self.device.communicator.rank == 0:

            available = len(potential_changes)
            needed = change_type_in_area.num_particles
            while needed > 0:
                if random() <= needed / available:
                    selected_changes.append(potential_changes[available - 1])
                    needed -= 1
                available -= 1

        selected_changes = self._comm.bcast(selected_changes)

        # Change the selected particles' types
        to_type_id = change_type_in_area.to_type.value

        for par_id in selected_changes:
            i = snapshot.particles.rtag[par_id]
            if i != _HOOMD_NOT_LOCAL:
                # ghost particles are out of range
                if i < snapshot.particles.typeid.shape[0]:
                    snapshot.particles.typeid[i] = to_type_id

        if change_type_in_area.from_type == ParticleType.adhesion:
            self._boundary.remove_adhesions(snapshot, selected_changes)

        if change_type_in_area.to_type == ParticleType.adhesion:
            self._boundary.add_adhesions(snapshot, selected_changes)

        tb = monotonic_ns()
        _logger.debug(f'apply_particle_type_changes took {(tb - ta) * 1e-6} ms')

    def _apply_adhesion_particle_moves(
            self, move_adhesion_particles: MoveAdhesionParticles,
            snapshot: LocalSnapshot) -> None:
        """Move adhesion particles to new locations

        Args:
            move_adhesion_particles: Description of the requested move
        """
        ta = monotonic_ns()
        for j, par_id in enumerate(move_adhesion_particles.par_id):
            i = snapshot.particles.rtag[par_id]
            if i != _HOOMD_NOT_LOCAL:
                if i < snapshot.particles.position.shape[0]:
                    snapshot.particles.position[i, :3] = \
                            move_adhesion_particles.new_pos[j] + self._pos_offset
        # This doesn't change the topology, so no need to update the boundary
        tb = monotonic_ns()

    def _set_state_from_ecm(self, ecm: MDState) -> None:
        """Updates the simulation with a new ECM description.

        This overwrites the current state with the one represented by ecm.

        Args:
            ecm: The new ECM to load.
        """
        snapshot = self._sim.state.get_snapshot()

        if self.device.communicator.rank == 0:
            snapshot.particles.N = len(ecm.particles.positions)
            if self._ndim ==3:
                snapshot.particles.position[:, :3] = ecm.particles.positions + self._pos_offset
            elif self._ndim ==2:
                snapshot.particles.position[:, :2] = ecm.particles.positions + self._pos_offset
            snapshot.particles.typeid[:] = ecm.particles.type_ids

            snapshot.bonds.N = len(ecm.bonds.typ)
            snapshot.bonds.group[:] = ecm.bonds.particle_groups
            snapshot.bonds.typeid[:] = ecm.bonds.typ

            snapshot.angles.N = len(ecm.angle_csts.typ)
            snapshot.angles.group[:] = ecm.angle_csts.particle_groups
            snapshot.angles.typeid[:] = ecm.angle_csts.typ

        self._integrator.forces.clear()
        self._bond_force = hoomd.md.bond.Harmonic()
        for bt in range(len(ecm.bond_types.r0)):
            self._bond_force.params[str(bt)] = {
                    'k': ecm.bond_types.k[bt],
                    'r0': ecm.bond_types.r0[bt]}
        self._integrator.forces.append(self._bond_force)

        self._bond_force_cache = {
                bt: (ecm.bond_types.k[bt], ecm.bond_types.r0[bt])
                for bt in range(len(ecm.bond_types.r0))}

        self._angle_cst_force = hoomd.md.angle.Harmonic()
        for act in range(len(ecm.angle_cst_types.t0)):
            self._angle_cst_force.params[str(act)] = {
                    'k': ecm.angle_cst_types.k[act],
                    't0': ecm.angle_cst_types.t0[act]}
        self._integrator.forces.append(self._angle_cst_force)

        self._angle_cst_force_cache = {
                act: (ecm.angle_cst_types.k[act], ecm.angle_cst_types.t0[act])
                for act in range(len(ecm.angle_cst_types.t0))}

        # Assigning the non-bonded interactions if defined.
        if hasattr(self,"_potential_VE"):
            if self._potential_VE["type"] == 'mie':
                cell = hoomd.md.nlist.Cell(buffer=self._potential_VE["r_buffer"])
                NB_potential = hoomd.md.pair.Mie(nlist=cell,default_r_cut=0,mode='shift')
                particle_types = ['free', 'boundary', 'adhesion', 'excluded','membrane','active_mem']
                for i in range(len(particle_types)):
                    for j in range(i,len(particle_types)):
                        NB_potential.params[(particle_types[i],particle_types[j])] = dict(epsilon = 0.0, sigma = 0, n = 0, m = 1)
                NB_potential.params[('free', 'membrane')] = self._potential_VE["fiber_cell_potential"]
                NB_potential.r_cut[('free', 'membrane')] = self._potential_VE["r_cut_fiber_cell"]
                NB_potential.params[('free', 'active_mem')] = self._potential_VE["fiber_act_potential"]
                NB_potential.r_cut[('free', 'active_mem')] = self._potential_VE["r_cut_fiber_act"]
                NB_potential.params[('free', 'free')] = self._potential_VE["fiber_fiber_potential"]
                NB_potential.r_cut[('free', 'free')] = self._potential_VE["r_cut_fiber_fiber"]
                self._integrator.forces.append(NB_potential)
        self._sim.state.set_snapshot(snapshot)

    def sparse_volume_exclusion_potential(self,input_string):
        """ Reading the parameters for the nonbonded potentials
        The input parameters start from a string that specifies the type of the potential
        followed by a number of parameteres.

        Currently only Mie potential with a shift and cut-off at the minumum is implemented.

        For Mie potential a format of 'Mie eps_cell-fiber sig_cell-fiber n_cell-fiber m_cell-fiber [eps_act-fiber sig_act-fiber n_act-fiber m_act-fiber] [eps_fiber-fiber sig_fiber-fiber n_fiber-fiber m_fiber-fiber] [r_cut_cell_fiber r_cut_act-fiber r_cut_fiber_fiber]
        where eps_cell-fiber is the epsilon value for cell-fiber interaction,
        sig_cell-fiber is the sigma value for cell-fiber interaction.
        n_cell-fiber is the n value for cell-fiber interaction.
        m_cell-fiber is the m value for cell-fiber interaction.
        sig_cell-fiber is the sigma value for cell-fiber interaction.
        eps_act-fiber is the epsilon value for active membrane-fiber interaction.
        sig_act-fiber is the sigma value for active membrane-fiber interaction.
        n_act-fiber is the n value for active membrane-fiber interaction.
        m_act-fiber is the m value for active membrane-fiber interaction.
        eps_fiber-fiber is the epsilon value for fiber-fiber interaction.
        sig_fiber-fiber is the sigma value for fiber-fiber interaction.
        n_fiber-fiber is the n value for fiber-fiber interaction.
        m_fiber-fiber is the m value for fiber-fiber interaction.
        r_cuts are the cut off distances for cell-fiber, act-fiber and fiber-fiber interactions.

        example inputs: volume_exclusion_potentials = Mie 1e-2 5 2 1 0.001 2.5 2 1
        volume_exclusion_potentials = Mie 1e-2 5 2 1

        """
        settings_list = re.split(r'[,\s;\t]+', input_string)
        potential_dict={}
        # Setting the type of the potential
        if settings_list[0].lower() == "mie":
            potential_dict["type"]="mie"
        else:
            raise RuntimeError("The first input in the volume exclusion ponential should be the type of the potential.\n Currently only Mie potential is implemented.")
        
        # Setting the parameters of the potential
        if potential_dict["type"]=="mie":
            try:
                values = [float(value) for value in settings_list[1:]]
            except ValueError:
                raise RuntimeError("Unexpected parameters for Mie potential.")

            if (len(values)== 4):
                potential_dict["fiber_cell_potential"] = dict(epsilon = values[0], sigma = values[1], n = values[2], m = values[3])
                potential_dict['r_cut_fiber_cell'] = (values[2]/values[3])**(1/(values[2]-values[3])) * values[1]
                potential_dict["fiber_act_potential"] = dict(epsilon = 0, sigma = 0, n = 0, m = 1)
                potential_dict['r_cut_fiber_act'] = 0
                potential_dict["fiber_fiber_potential"] = dict(epsilon = 0, sigma = 0, n = 0, m = 1)
                potential_dict['r_cut_fiber_fiber'] = 0
            elif (len(values)==8):
                potential_dict["fiber_cell_potential"] = dict(epsilon = values[0], sigma = values[1], n = values[2], m = values[3])
                potential_dict['r_cut_fiber_cell'] = (values[2]/values[3])**(1/(values[2]-values[3])) * values[1]
                potential_dict["fiber_act_potential"] = dict(epsilon = 0, sigma = 0, n = 0, m = 1)
                potential_dict['r_cut_fiber_act'] = 0
                potential_dict["fiber_fiber_potential"] = dict(epsilon = values[4], sigma = values[5], n = values[6], m = values[7])
                potential_dict['r_cut_fiber_fiber'] = (values[6]/values[7])**(1/(values[6]-values[7])) * values[5]
            elif (len(values)==15):
                potential_dict["fiber_cell_potential"] = dict(epsilon = values[0], sigma = values[1], n = values[2], m = values[3])
                potential_dict['r_cut_fiber_cell'] = values[12]
                potential_dict["fiber_act_potential"] = dict(epsilon = values[4], sigma = values[5], n = values[6], m = values[7])
                potential_dict['r_cut_fiber_act'] = values[13]
                potential_dict["fiber_fiber_potential"] = dict(epsilon = values[8], sigma = values[9], n = values[10], m = values[11])
                potential_dict['r_cut_fiber_fiber'] = values[14]
            else:
                raise RuntimeError("A number of 4, 8 or 15 input values are requested for the Mie potential.")
            potential_dict["r_buffer"] = max(potential_dict['r_cut_fiber_cell'], potential_dict['r_cut_fiber_fiber'],potential_dict['r_cut_fiber_act'])
        return potential_dict

    def run(self) -> None:
        """Run the MD simulation for the configured number of steps"""
        ta = monotonic_ns()
        if self._sim_type == "Energy minimization":
            self.reset_convergence()
            fltr = self._sim.operations.integrator.methods[0].filter
            run_counter= 0
            max_em_trials = 5
            while not (self._sim.operations.integrator.converged):
                _logger.info(f'Trying to minimizing energy...')
                self._sim.run(self._its)
                run_counter += 1
                if run_counter >max_em_trials:
                    _logger.info(f'More than {max_em_trials} energy minimization attempts without convergence! Skipping...')
                    break
        else:
            self._sim.run(self._its)
        tb = monotonic_ns()
        _logger.debug(f'run took {(tb - ta) * 1e-6} ms')
        _logger.info(f'sim timesteps per second: {self._sim.tps}')
