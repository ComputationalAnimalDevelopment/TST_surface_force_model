from dataclasses import dataclass
from typing import Union


@dataclass
class GenerationParameters:
    """Relevant parameters for ECM generation

    The spatial domain of the model is [-Lx, Lx] x [-Ly, Ly], but fibers will
    be generated outside of this to ensure density is uniform also near the
    edges.

    Attributes:
        box_size_x (int): Twice Lx, make sure it matches `sizex` in the .par
                file
        box_size_y (int): Twice Ly, make sure it matches `sizey` in the .par
                file
        Lx (float): Maximum absolute coordinate in the x direction
        Ly (float): Maximum absolute coordinate in the y direction

        fixed_boundary (bool): Whether to fix particles outside the domain
        bottom_fixed (bool): Whether to fix particles below the bottom (-Ly)
                border of the domain. Only applies if `fixed_boundary` is
                False.
        top_fixed (bool): Whether to fix particles above the top (+Ly)
                border of the domain. Only applies if `fixed_boundary` is
                False.

        network_type (str): The type method used for network generation, can be "random" (default), "outside square" or "file" 
        network_square_size (float): The square size used in the method "outside square"
        network_file (str): The path to an image file [2D matrix] used for generating the fibers using the "file" method.

        contour_length (float): Length of fiber along the curve
        strands (int): Number of fibers to generate
        beads (int): Number of particles per fiber to create

        spring_r0 (float): Bond reference length
        spring_k (float): Stiffness of bond springs
        crosslink_k (float): Stiffness of crosslinker bond springs

        helix_angle (float): Curvature of the fibers
        bend_t0 (float): Angle constraint reference angle
        bend_k (float): Angle constraint stiffness

        crosslink_method (str): The method used for corsslinking the network. It can take values "random" (default), or "max_distance".
        num_init_crosslinks (int): Number of initial crosslinks to generate.
        crosslink_max_r (float): Maximum distance over which a crosslink
                will be generated.
        crosslink_quant_step (float): Quantisation step for crosslinker
                rest lengths, to limit the number of distinct bond types.
        crosslink_bin_size (float): Size of bins used to distribute
                crosslinkers evenly.

        crosslink_mask (str): Path to a file containing 2D matrix of 1s or 0s used for masking the crosslinker generation. 

        volume_exclusion_enabled (bool): Whether to include volume exclusion effects or not
        max_membrane_beads (int): The maximum number of beads allowed in the membrane.

        channel_width (float): The width of the channel in the middle of the domain.

        applied_force_ymax (float): The maximum y coordinate for applying the external force.
        applied_force_ymin (float): The minimum y coordinate for applying the external force.
        applied_force (float): The magnitude of the external force to be applied in the y direction
    """
    box_size_x: int
    box_size_y: int
    Lx: float
    Ly: float

    fixed_boundary: bool
    bottom_fixed: bool
    top_fixed: bool
    mask_fixed: str

    network_type: str
    network_square_size: float
    network_file_path: str
    vertex_file_path: str
    partner_file_path: str
    periodic_network: bool

    contour_length: float
    strands: int
    beads: int

    spring_r0: float
    spring_k: float
    crosslink_k: float

    helix_angle: float
    bend_t0: float
    bend_k: float

    crosslink_method: str
    num_init_crosslinks: int
    crosslink_max_r: float
    crosslink_quant_step: float
    crosslink_bin_size: float
    crosslink_mask: str

    volume_exclusion_enabled: bool
    max_membrane_beads: int

    channel_width: float
    

@dataclass
class EvolutionParameters:
    """Relevant parameters for ECM evolution.

    Attributes:
        box_size_x (int): Twice Lx, make sure it matches `sizex` in the .par
                file
        box_size_y (int): Twice Ly, make sure it matches `sizey` in the .par
                file

        contour_length (float): Length of fiber along the curve

        md_use_gpu (bool): Whether to run the md simulation on GPU or not
        md_seed (int): Random seed for reproducibility

        md_dt (float): MD timestep
        md_its (int): Number of timesteps to run for subsequent equilibrations

        overdamped (bool): Whether to use an overdamped integrator during
                initial equilibration (Brownian dynamics) or not (Langevin
                dynamics)
        md_kT (float): Integrator kT
        viscosity (float): Integrator viscosity setting

        volume_exclusion_enabled (bool): Whether to include volume exclusion effects or not
        volume_exclusion_potentials (string): Settings for the volume exclusion potential.
        active_membrane_threshold (float): Threshold value of Act field for active_mem particles.

        log_interval_h5 (int): The interval of logging network properties to h5 file.
        log_file_h5 (string): The file path for the logged h5 file.
        dump_interval_GSD (int): The interval of dumping network beads into GSD file.
        dump_file_GSD (string): The file path for the dumped GSD file.

        applied_force_ymax (float): The maximum y coordinate for applying the external force.
        applied_force_ymin (float): The minimum y coordinate for applying the external force.
        applied_force (float): The magnitude of the external force to be applied in the y direction
    """
    box_size_x: int
    box_size_y: int
    contour_length: float
    periodic_network: bool

    md_use_gpu: bool
    md_seed: int

    md_dt: float
    md_its: int

    overdamped: bool
    md_kT: float
    viscosity: float
    force_tol: float
    energy_tol: float
    angmom_tol: float
    network_type: str

    volume_exclusion_enabled: bool
    volume_exclusion_potentials: str

    active_membrane_threshold: float

    integrator: str

    log_interval_h5: int
    log_file_h5: str
    dump_interval_GSD: int
    dump_file_GSD: str

    applied_force_ymax: float
    applied_force_ymin: float
    applied_force: float
