from tissue_simulation_toolkit.ecm.muscle3 import (
        decode_cell_ecm_interactions, decode_mdstate, encode_mdstate,
        encode_ecm_boundary_state, from_settings)
from tissue_simulation_toolkit.ecm.muscle3_mpi_wrapper import Instance
from tissue_simulation_toolkit.ecm.parameters import EvolutionParameters
from tissue_simulation_toolkit.ecm.simulation import Simulation

from tissue_simulation_toolkit.ecm.make_ecm import (
    impose_default_settings as impose_generation_defaults
)

import hoomd
import hoomd.md
from libmuscle import Message
import numpy as np
import os
from ymmsl import Operator

import logging
from typing import Any, Dict, List


_logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)
    instance = Instance({
        Operator.F_INIT: ['ecm_in'],
        Operator.O_I: ['ecm_boundary_state_out', 'state_out'],
        Operator.S: ['cell_ecm_interactions_in'],
        Operator.O_F: ['ecm_out']})

    # 1) apply network / generation defaults from make_ecm
    impose_generation_defaults(instance.instance)

    # 2) apply simulation-specific defaults from this file
    impose_default_settings(instance)

    while instance.reuse_instance():
        # F_INIT
        par = from_settings(EvolutionParameters, instance)
        mcs = instance.get_setting('mcs', 'int')
        try:
            state_output_interval = instance.get_setting('state_output_interval', 'int')
        except KeyError:
            state_output_interval = mcs + 1

        msg = instance.receive('ecm_in')
        ecm = decode_mdstate(msg.data)

        # Running the simulation
        sim = Simulation(par, ecm)

        # deforming the box
        #box_resize = hoomd.update.BoxResize(
        #    trigger=hoomd.trigger.And([hoomd.trigger.Periodic(10),hoomd.trigger.After(10000),hoomd.trigger.Before(20000)]),
        #    box=simple_shear_deformation()
        #)        
        #sim._sim.operations.updaters.append(box_resize)

        if (par.log_interval_h5>0 and len(par.log_file_h5)>0):
            log_to_h5(sim,par.log_file_h5,par.log_interval_h5)
        if (par.dump_interval_GSD>0 and len(par.dump_file_GSD)>0):
            write_to_gsd(sim, par.dump_file_GSD,par.dump_interval_GSD)

        # apply force
        apply_force(sim,[0, par.applied_force,0],y_range = [par.applied_force_ymin, par.applied_force_ymax])

        for i in range(mcs):
            # O_I
            if instance.is_connected('state_out'):
                if i % state_output_interval == 0:
                    state = sim.get_state()
                    instance.send('state_out', Message(i, data=encode_mdstate(state)))

            boundary = encode_ecm_boundary_state(sim.get_boundary_state())
            msg = Message(msg.timestamp, data=boundary)
            instance.send('ecm_boundary_state_out', msg)

            # S
            msg = instance.receive('cell_ecm_interactions_in', default=Message(0.0))
            if msg.data is not None:
                sim.apply_interactions(decode_cell_ecm_interactions(msg.data))

            sim.run()

        # O_F
        message = Message(msg.timestamp, data=encode_mdstate(sim.get_state()))
        instance.send('ecm_out', message)

if __name__ == '__main__':
    main()

def log_to_h5(sim,log_file,interval=1000):
    """ A function to log the simulation data to a hdf5 file.
    Note: Most of the time the logged data is only accessible when the simulation finishes."""
    thermodynamic_properties = hoomd.md.compute.ThermodynamicQuantities(
                                filter=hoomd.filter.All())
    sim._sim.operations.computes.append(thermodynamic_properties)
    logger = hoomd.logging.Logger(categories=['scalar', 'sequence'])
    logger.add(thermodynamic_properties)
    logger.add(sim._sim, quantities=['timestep', 'walltime'])
    hdf5_writer = hoomd.write.HDF5Log(
            trigger=hoomd.trigger.Periodic(interval), filename=log_file, mode='x', logger=logger
            )
    sim._sim.operations.writers.append(hdf5_writer)

def write_to_gsd(sim,gsd_file,interval=1000):
    """
    Write the simulation state to a GSD file.
    """
    gsd_writer = hoomd.write.GSD(
        filename=gsd_file, trigger=hoomd.trigger.Periodic(interval), mode="xb"
        )
    sim._sim.operations.writers.append(gsd_writer)

class simple_shear_deformation(hoomd.variant.box.BoxVariant):
    def __init__(self):
        hoomd.variant.box.BoxVariant.__init__(self)

    def __call__(self, timestep):
        return [116 , 116, 116, (timestep-10000) / 10000 *0.05, 0, 0]

class peridic_shear_deformation(hoomd.variant.box.BoxVariant):
    def __init__(self):
        hoomd.variant.box.BoxVariant.__init__(self)

    def __call__(self, timestep):
        t_0 = 10000
        omega = 5/1000
        gamma_max = 0.05
        return [116 , 116, 116, gamma_max*np.sin(omega*(timestep-t_0)), 0, 0]

def impose_default_settings(instance):
    # This is a function used for setting default settings in the instance
    # in case it was not specified in the ymmsl file.

    default_setting_dic = { "integrator": "Brownian Dynamics",
                            "viscosity":  10.0,
                            "force_tol":  1e-2,
                            "angmom_tol": 1e-2,
                            "energy_tol": 1e-7,
                            "dump_interval_GSD": -1,
                            "dump_file_GSD":  "",
                            "log_interval_h5": -1,
                            "log_file_h5":       "",
                            "periodic_network":  False,
                            "applied_force_ymax": np.inf,
                            "applied_force_ymin": -np.inf,
                            "applied_force": 0.0,
                            "active_membrane_threshold": np.inf
                           }

    # Append default settings from base instance
    base = instance.instance._settings_manager.base

    # Mirror make_ecm-specific settings into generic ones if needed
    if "make_ecm.volume_exclusion_enabled" in base and "volume_exclusion_enabled" not in base:
        base["volume_exclusion_enabled"] = base["make_ecm.volume_exclusion_enabled"]

    if "make_ecm.max_membrane_beads" in base and "max_membrane_beads" not in base:
        base["max_membrane_beads"] = base["make_ecm.max_membrane_beads"]

    # Append simulation defaults
    for key, val in default_setting_dic.items():
        if key not in base:
            base[key] = val
    
    if 'volume_exclusion_potentials' not in base.keys():
        base['volume_exclusion_potentials'] = "Mie 1e-2 5 2 1 0.001 2.5 2 1"

    return instance

def apply_force(sim, force_vec, x_range = [-np.inf,np.inf],y_range=[-np.inf,np.inf]):
    """ Apply a constant force to the particles in the specified region.
    The region is defined at the beginning of the simulation and does not change with time.
    """
    if np.linalg.norm(force_vec) != 0:
        snapshot = sim._sim.state.get_snapshot()
        if snapshot.communicator.rank == 0:
            position = snapshot.particles.position
            y = position[:, 1]
            x = position[:, 0]
            mask = np.logical_and(np.logical_and(x >= x_range[0], x <= x_range[1]), np.logical_and(y >= y_range[0], y <= y_range[1]))
            selected_tags = np.where(mask)[0]
            group = hoomd.filter.Tags(selected_tags.tolist())
            constant_force = hoomd.md.force.Constant(filter = group)
            constant_force.constant_force['free'] = tuple(force_vec)
            sim._integrator.forces.append(constant_force)
