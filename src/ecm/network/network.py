"""
Initialises the matrix network based on the passed parameter file 'par'.
Defines a network class, which uses the local binner module.
Provides functions to initialise and query network properties. 
"""

# system modules
import itertools
import decimal
from collections import defaultdict
import logging
from PIL import Image

# installed modules
import numpy as np
from scipy.signal import convolve2d
from scipy.spatial.distance import pdist, squareform


# local modules
import tissue_simulation_toolkit.ecm.network.binner as binner


_logger = logging.getLogger(__name__)


class Network:
    """
    Network construction.
    """

    def __init__(self):
        # particles
        self.pos = []
        self.particles_typeid = []
        self.particle_types = ['free', 'boundary', 'adhesion', 'excluded','membrane','active_mem']

        # linear bonds between particles
        self.bonds_group = []
        self.bonds_typeid = []
        self.bonds_k = []
        self.bonds_r0 =[]
        self.bond_types = ['polymer']

        # angular bonds between particles
        self.angles_group = []
        self.angles_typeid = []
        self.angle_types_k = []
        self.angle_types_t0 = []
        self.angle_types = ['polymer_bend']

        # crosslinkers
        self.crosslink_vertices = [] # not needed for hoomd, but useful for computing DH
        self.crosslink_list = []
        self.crosslink_typeid = []
        self.crosslink_types = []
        self.crosslink_k = []
        self.crosslink_r0 = []


    def build_strands(self, par):
        """
        Instantiate position of fiber particles, and their linear and angular bonds.
        
        ####################################################
        #  Bond generation and angle generation example:   #
        #  beads = 3 strands = 4                           #
        #  bond_group should be as ((beads-1)*3, 2 matrix) #
        #  0 ,1  strand 0                                  #
        #  1 ,2                                            #
        #  3 ,4  strand 1                                  #
        #  4 ,5                                            #
        #  5 ,6  strand 2                                  #
        #  7 ,8                                            #
        #  8 ,9  strand 3                                  #
        #  10,11                                           #
        #  11,12                                           #
        # The first column can be written as:              #
        #         [0,     [0,                              #
        #          0,      1                               #
        #          1,      0                               #
        #  beads*  1,  +   1                               #
        #          2,      0                               #
        #          2,      1                               #
        #          3,      0                               #
        #          3]      1]                              #
        # And the second column slightly different.        #
        ####################################################
        """

        ### Read parameter values
        num_total_particles = par.strands*par.beads
        num_fibers          = par.strands
        particles_per_fiber = par.beads

        if par.network_type == "random":

            # The particles are seeded in a slightly larger area than the simulation box.
            # This prevents low fiber concentration at the edges.
            xbox = par.Lx * 2.0 + par.contour_length
            ybox = par.Ly *2.0 + par.contour_length

            pos = np.zeros((num_fibers, particles_per_fiber, 2))
            pos[:, 0, 0] = np.random.uniform(-par.contour_length, xbox, size=num_fibers)
            pos[:, 0, 1] = np.random.uniform(-par.contour_length, ybox, size=num_fibers)

            angles = np.random.uniform(0, 2*np.pi, size=num_fibers)

            # compute segment length based upon contour length
            # if the helix angle is 0, this is equivalent to (particles_per_fiber-1)*par.spring_r0
            segment_rest_length = par.contour_length / (particles_per_fiber-1)

            if np.cos(par.helix_angle) != 0:
                h = segment_rest_length / np.cos(par.helix_angle)   # was: h = par.contour_length / (particles_per_fiber - 1)
            else:
                _logger.warning("np.cos(par.helix_angle) = 0, check stand generation!")
                h = par.contour_length / (particles_per_fiber - 1) # I don't think this is right, but let's leave it for now.

            for bead in range(particles_per_fiber)[1:]:
                coss = np.cos(angles)
                sins = np.sin(angles)
                pos[:, bead, :] = pos[:, bead-1, :] + h*np.column_stack([coss, sins])

        elif par.network_type == "outside square":
            # The particles are seeded in a slightly larger area than the simulation box.
            # This prevents low fiber concentration at the edges.
            xbox = par.Lx * 2.0 + par.contour_length
            ybox = par.Ly *2.0 + par.contour_length

            if par.network_square_size == -1.0:
                raise RuntimeError("For using the 'outside square' method the value of network_square_size should be specified.")
            square_size = par.network_square_size
            pos = np.zeros((num_fibers, particles_per_fiber, 2))
            for i in range(num_fibers):
                pos_x =  np.random.uniform(-par.contour_length, xbox)
                pos_y =  np.random.uniform(-par.contour_length, ybox)
                while (pos_x <= par.Lx + square_size and pos_x >= par.Lx - square_size) and (pos_y <= par.Ly + square_size and pos_y >= par.Ly - square_size):
                    pos_x =  np.random.uniform(-par.contour_length, xbox)
                    pos_y =  np.random.uniform(-par.contour_length, ybox)
                pos[i, 0, 0] = pos_x
                pos[i, 0, 1] = pos_y

            angles = np.random.uniform(0, 2*np.pi, size=num_fibers)

            # compute segment length based upon contour length
            # if the helix angle is 0, this is equivalent to (particles_per_fiber-1)*par.spring_r0
            segment_rest_length = par.contour_length / (particles_per_fiber-1)

            if np.cos(par.helix_angle) != 0:
                h = segment_rest_length / np.cos(par.helix_angle)   # was: h = par.contour_length / (particles_per_fiber - 1)
            else:
                _logger.warning("np.cos(par.helix_angle) = 0, check stand generation!")
                h = par.contour_length / (particles_per_fiber - 1) # I don't think this is right, but let's leave it for now.

            for bead in range(particles_per_fiber)[1:]:
                coss = np.cos(angles)
                sins = np.sin(angles)
                pos[:, bead, :] = pos[:, bead-1, :] + h*np.column_stack([coss, sins])

        elif par.network_type=="file":
            pos = self.network_from_image(par)

        else:
            raise RuntimeError("Unknown network type: " + par.network_type)
        
        self.pos = pos.reshape( (num_total_particles, 2))
        
        if par.periodic_network:
            self.pos[:, 0] = self.pos[:, 0] % par.box_size_x
            self.pos[:, 1] = self.pos[:, 1] % par.box_size_y

        self.particles_typeid = np.zeros( num_total_particles, dtype=int ) # 0 is the id for type 'free'
        if par.fixed_boundary:
            boundary_particles = ( abs(self.pos[:, 0]) > par.Lx ) | ( abs( self.pos[:,1] ) > par.Ly )
            self.particles_typeid[boundary_particles] = 1
            _logger.info("all boundary particles are fixed")
        elif par.mask_fixed:
            fixing_mask = np.loadtxt(par.mask_fixed).astype(bool)
            box_offset= [0,0]
            # Normalize coordinates (shape: Nx2)
            normalized_coords = np.column_stack((
                (self.pos[:, 0] - box_offset[0]) / par.box_size_x,
                (self.pos[:, 1] - box_offset[1]) / par.box_size_y
                ))

            # Convert to indices
            indices = np.column_stack((
                (normalized_coords[:, 0] * fixing_mask.shape[0]).astype(int) % fixing_mask.shape[0],
                (normalized_coords[:, 1] * fixing_mask.shape[1]).astype(int) % fixing_mask.shape[1]
                ))

            # Get mask values at particle positions
            fixed_ids = fixing_mask[indices[:, 1], indices[:, 0]]

            # Apply fixing
            self.particles_typeid[fixed_ids] = 1
        else:
            if par.bottom_fixed:
                bottom_limit = par.box_size_y / 2.0 - 0.9 * par.Ly
                boundary_particles = self.pos[:, 1] < bottom_limit
                self.particles_typeid[boundary_particles] = 1
                _logger.info("bottom particles are fixed")

            if par.top_fixed:
                top_limit = par.box_size_y / 2.0 + 0.9 * par.Ly
                boundary_particles = self.pos[:, 1] > top_limit
                self.particles_typeid[boundary_particles] = 1
                _logger.info("top particles are fixed")


        ### Bond generation
        bonds_indices = np.repeat(particles_per_fiber*np.arange( 0, num_fibers, dtype = int), particles_per_fiber-1)

        self.bonds_group = np.empty( shape=(num_fibers*(particles_per_fiber-1), 2), dtype=int)
        self.bonds_group[:, 0] = bonds_indices + np.tile( np.arange(0, particles_per_fiber-1, 1, dtype = int), num_fibers)
        self.bonds_group[:, 1] = bonds_indices + np.tile( np.arange(1, particles_per_fiber, 1, dtype=int), num_fibers )
        self.bonds_group = self.bonds_group.tolist()

        self.bonds_typeid = [0] * len(self.bonds_group)
        self.bonds_k = [par.spring_k] * len(self.bonds_group)
        self.bonds_r0 = [par.spring_r0] * len(self.bonds_group)

        ### Angle generation
        angles_indices = np.repeat(particles_per_fiber*np.arange( 0, num_fibers, dtype = int), particles_per_fiber-2)

        self.angles_group = np.empty( shape=(num_fibers*(particles_per_fiber-2), 3), dtype=int)
        self.angles_group[:, 0] = angles_indices + np.tile( np.arange(0, particles_per_fiber-2, 1, dtype = int), num_fibers)
        self.angles_group[:, 1] = angles_indices + np.tile( np.arange(1, particles_per_fiber-1, 1, dtype=int), num_fibers )
        self.angles_group[:, 2] = angles_indices + np.tile( np.arange(2, particles_per_fiber, 1, dtype=int), num_fibers )
        self.angles_group = self.angles_group.tolist()
        
        self.angles_typeid = [0] * len(self.angles_group)
        self.angle_types_k = [par.bend_k]
        self.angle_types_t0 = [par.bend_t0]

        _logger.debug(f'self.bonds_group: {self.bonds_group}')
        _logger.debug(f'self.bonds_typeid: {self.bonds_typeid}')
        _logger.debug(f'self.bonds_k: {self.bonds_k}')
        _logger.debug(f'self.bonds_r0: {self.bonds_r0}')
        _logger.debug(f'self.angles_group: {self.angles_group}')
        _logger.debug(f'self.angles_typeid: {self.angles_typeid}')
        _logger.debug(f'self.angle_types_k: {self.angle_types_k}')
        _logger.debug(f'self.angle_types_t0: {self.angle_types_t0}')


    def max_distance_crosslinker(self, par):
        """
        Creates crosslinks between all bead pairs within
        par.crosslink_max_r.
        """


        def roundNearestDecimal(num, dec, digits):
            """
            Round a number to the nearest decimal with digits precision.
            E.g. 
            - roundNearestDecimal(0.4, 0.5) = 0.5
            - roundNearestDecimal(0.6, 0.5) = 0.5
            - roundNearestDecimal(0.8, 0.5) = 1.0
            """
            return round(round(num / dec) * dec, digits)

        def map_bead_to_fiber(bead):
            """
            Returns the ID of the fiber that bead belongs to.
            """
            b = par.beads
            fiber_id = bead // b
            return fiber_id

        def mask_checker(crosslink_mask, bead1_pos, bead2_pos,box_size= [par.box_size_x, par.box_size_y], box_offset = [0,0]):
            """
            Check if the location of the potential crosslinker is allowed by the mask.
            The location is determined as the midpoint between bead1 and bead2.
            """
            if len(par.crosslink_mask) == 0:
                return True
            else:
                mid_point = (bead1_pos + bead2_pos) / 2
                mid_point = [(mid_point[0]-box_offset[0])/box_size[0], (mid_point[1]-box_offset[1])/box_size[1]] # converting to relative coordinates
                mid_point = (int(mid_point[0]*crosslink_mask.shape[0]-1) % crosslink_mask.shape[0], int(mid_point[1]*crosslink_mask.shape[1]-1) % crosslink_mask.shape[1])  # converting to pixel coordinate in the mask
                return crosslink_mask[mid_point[1], mid_point[0]]

        # ============================================================
        # Bond typing setup
        # ============================================================

        max_r = par.crosslink_max_r
        qstep = par.crosslink_quant_step

        d = decimal.Decimal(str(qstep))
        crosslinker_rounding_digits = -d.as_tuple().exponent

        self.possible_r0 = [
            roundNearestDecimal(i, qstep, crosslinker_rounding_digits)
            for i in np.linspace(qstep, max_r, int(max_r / qstep))]

        self.possible_typeid = [i + 1 for i in range(len(self.possible_r0))]

        self.possible_types = ["crosslink_" + str(i) for i in self.possible_typeid]

        self.possible_k = [par.crosslink_k] * len(self.possible_r0)

        # ============================================================
        # Load mask
        # ============================================================

        crosslink_mask_flag = False

        if len(par.crosslink_mask) > 0:
            crosslink_mask = np.loadtxt(par.crosslink_mask).astype(bool)
            crosslink_mask_flag = True

        # ============================================================
        # Positions
        # ============================================================

        pos = np.asarray(self.pos)
        num_beads = len(pos)

        # ============================================================
        # Build periodic distance matrix
        # ============================================================

        dx = pos[:, np.newaxis, 0] - pos[np.newaxis, :, 0]
        dy = pos[:, np.newaxis, 1] - pos[np.newaxis, :, 1]

        # minimum-image convention
        dx -= par.box_size_x * np.round(dx / par.box_size_x)
        dy -= par.box_size_y * np.round(dy / par.box_size_y)

        pairwise_distances = np.sqrt(dx * dx + dy * dy)

        # ============================================================
        # Existing bonds exclusion set
        # ============================================================

        existing_bonds = set()

        for bond in self.bonds_group:
            i, j = bond
            existing_bonds.add((min(i, j), max(i, j)))

        # Also avoid duplicates with already-created crosslinks
        existing_bonds.update((min(i, j), max(i, j)) for i, j in self.crosslink_list)

        # ============================================================
        # Main crosslink generation loop
        # ============================================================

        for i in range(num_beads):
            fiber_i = map_bead_to_fiber(i)
            for j in range(i + 1, num_beads):
                # ----------------------------------------------------
                # Skip same-fiber pairs
                # ----------------------------------------------------

                fiber_j = map_bead_to_fiber(j)

                if fiber_i == fiber_j:
                    continue

                # ----------------------------------------------------
                # Canonical ordering
                # ----------------------------------------------------

                bond_pair = (min(i, j), max(i, j))

                # ----------------------------------------------------
                # Skip existing bonds
                # ----------------------------------------------------

                if bond_pair in existing_bonds:
                    continue

                # ----------------------------------------------------
                # Distance cutoff
                # ----------------------------------------------------

                r = pairwise_distances[i, j]

                if r > max_r:
                    continue

                # ----------------------------------------------------
                # Mask check
                # ----------------------------------------------------

                bead1 = pos[i]
                bead2 = pos[j]
                if crosslink_mask_flag:
                    if not mask_checker(crosslink_mask,bead1,bead2,):
                        continue

                # ----------------------------------------------------
                # Quantize r0
                # ----------------------------------------------------

                r0_rounded = roundNearestDecimal(r,qstep,crosslinker_rounding_digits,)

                quantized_r0 = max(r0_rounded, qstep)

                # nearest allowed r0
                r0_index = np.argmin(np.abs(np.array(self.possible_r0) - quantized_r0))
                final_r0 = self.possible_r0[r0_index]

                # ----------------------------------------------------
                # Store crosslink
                # ----------------------------------------------------

                self.crosslink_list.append(bond_pair)
                self.crosslink_r0.append(final_r0)
                self.crosslink_typeid.append(self.possible_typeid[r0_index])
                self.crosslink_k.append(self.possible_k[r0_index])
                self.crosslink_vertices.extend(bond_pair)
                existing_bonds.add(bond_pair)

        # ============================================================
        # Final bookkeeping
        # ============================================================

        self.crosslink_types = self.possible_types
        self.bond_types.extend(self.crosslink_types)
        self.bonds_group.extend(self.crosslink_list)
        self.bonds_typeid.extend(self.crosslink_typeid)
        self.bonds_k.extend(self.crosslink_k)
        self.bonds_r0.extend(self.crosslink_r0)

        # ============================================================
        # Logging
        # ============================================================

        _logger.info("")
        _logger.info(
            f"Number of crosslinks created: "
            f"{len(self.crosslink_list)}"
        )

    def distribute_crosslinkers(self, par):
        """
        Assumption: Crosslink formation probability is proportional to local fiber density.
        The network is binned with a lattice (!= CPM lattice).
        For each bin p, count the number n of distinct fibers going through p and its Moore neighbourhood (duplicates are removed).
        Divide n in each bin p by the sum of n_p over all bins to get the probability density.
        Draw a number of bins (sample size = number of crosslinks requested) with probability given by calculated density.
        Check the distance between any two pair of beads from different fibers in the bin.
        Sample one pair of beads with probability weighted by their distance.
        If at least one pair is close enough: Add crosslinking bond to this location. If no: No crosslink is formed.
        """

        def sample_from_2d_array(array, size):
            """
            Sample 'size' indices from array with weights as in the array.
            """
            # Create a flat copy of the array
            flat = array.flatten()

            # Then, sample an index from the 1D array with the
            # probability distribution from the original array
            sample_index = np.random.choice(a=flat.size, p=flat, replace=True, size=size)

            # Take this index and adjust it so it matches the original array
            adjusted_index = np.unravel_index(sample_index, array.shape)
            return list(zip(*adjusted_index))


        def map_bead_to_fiber(bead):
            """
            Returns the ID of the fiber that bead belongs to.
            """
            b = par.beads
            fiber_id = bead // b
            return fiber_id


        def crosslink_r_dist(r):  
            """
            Returns the probabilty of forming a crosslink at distance r.
            The probabilty decreases linearly with increasing r as:
            p = -(2/(max_r**2))*r + 2/max_r     
            """
            max_r = par.crosslink_max_r
            p = 0
            if r <= max_r:
                p = -(2/(max_r**2))*r + 2/max_r  # mx + b
            return p


        def magnitude(x):
            """
            Returns magnitude of vector x.
            Faster than calling np.linalg.norm()
            """
            mag = np.sqrt(x.dot(x))
            return(mag)


        def roundNearestDecimal(num, dec, digits):
            """
            Round a number to the nearest decimal with digits precision.
            E.g. 
            - roundNearestDecimal(0.4, 0.5) = 0.5
            - roundNearestDecimal(0.6, 0.5) = 0.5
            - roundNearestDecimal(0.8, 0.5) = 1.0
            """
            return round(round(num / dec) * dec, digits)
        
        def mask_checker(crosslink_mask, bead1_pos, bead2_pos,box_size= [par.box_size_x, par.box_size_y], box_offset = [0,0]):
            """
            Check if the location of the potential crosslinker is allowed by the mask.
            The location is determined as the midpoint between bead1 and bead2.
            """
            if len(par.crosslink_mask) == 0:
                return True
            else:
                mid_point = (bead1_pos + bead2_pos) / 2
                mid_point = [(mid_point[0]-box_offset[0])/box_size[0], (mid_point[1]-box_offset[1])/box_size[1]] # converting to relative coordinates
                mid_point = (int(mid_point[0]*crosslink_mask.shape[0]-1) % crosslink_mask.shape[0], int(mid_point[1]*crosslink_mask.shape[1]-1) % crosslink_mask.shape[1])  # converting to pixel coordinate in the mask
                return crosslink_mask[mid_point[1], mid_point[0]]

        pos = self.pos
        bonds_group = self.bonds_group 

        # limit number of distinct bond types for hoomd by quantization of crosslinker rest lengths
        max_r = par.crosslink_max_r
        qstep = par.crosslink_quant_step
        d = decimal.Decimal(str(qstep))
        crosslinker_rounding_digits = -d.as_tuple().exponent

        # want order 10 bonds at most, rounding needed to avoid numerical errors
        self.possible_r0     = [ roundNearestDecimal(i, qstep, crosslinker_rounding_digits) 
                            for i in np.linspace(qstep, max_r, int(max_r/qstep)) ]
        self.possible_typeid = [i+1 for i in range(len(self.possible_r0))]  # start at 1 because bonds are type id 0
        self.possible_types  = ['crosslink_' + str(i) for i in self.possible_typeid]
        self.possible_k      = [par.crosslink_k]*len(self.possible_r0)               # right now all the same
        

        # bin the network - note that the binning lattice is not the same as the CPM lattice!
        bin_size_x = par.crosslink_bin_size
        bin_size_y = par.crosslink_bin_size
        num_bins_x = int(par.box_size_x / bin_size_x)
        num_bins_y = int(par.box_size_y / bin_size_y)

        # initialise the binner
        crosslink_binner = binner.FiberBin(num_bins_x, num_bins_y, 
                                           bin_size_x, bin_size_y, 
                                           par.beads, par.strands, 
                                           par.box_size_x, par.box_size_y)
                
        # bin by taking all fiber beads and interpolating points between them
        # also generates 'bonds_in_bin' -- count of bonds in each bin
        crosslink_binner.bin_bonds(np.array(pos))

        # number of bonds in each bin
        bonds_in_bin = np.array(crosslink_binner.bonds_in_bin)

        # get the density = bond segments in the Moore neighbourhood
        filt = np.ones((3, 3))  # Moore NBH
        bonds_nbhd_sum = convolve2d(bonds_in_bin, filt, mode='same') # discard padding

        # this overcounts pairings! self-pairings are allowed!
        num_pairing_bin_array = (0.5 * (bonds_nbhd_sum - 1) * bonds_nbhd_sum) # n choose 2
        total_num_pairings = num_pairing_bin_array.sum()
                
        crosslink_mask_flag = False
        if len(par.crosslink_mask) > 0:
            crosslink_mask = np.loadtxt(par.crosslink_mask).astype(bool)
            crosslink_mask_flag = True

        if total_num_pairings > 0:
            sampled_bins = sample_from_2d_array(num_pairing_bin_array / total_num_pairings, par.num_init_crosslinks)

            for (ny, nx) in sampled_bins:

                # collect all bonds in bin and its Moore neighbourhood
                bonds_in_nbhd = []
                for dx, dy in itertools.product([-1, 0, 1], [-1, 0, 1]): # Moore NBH
                    if 0 <= nx+dx and nx+dx < num_bins_x and 0 <= ny+dy and ny+dy < num_bins_y:  # check for lattice boundaries
                        bonds_in_nbhd.extend(crosslink_binner.bondIDs_in_bin[ny+dy][nx+dx])
                bonds_in_nbhd = list(set(bonds_in_nbhd))  # remove duplicates

                # get unique pairings between different beads of fibers
                """
                - works as follows:
                -- simple example with 3 beads per strand
                -- beads => [ 0, 1, 3, 4, 5, 7, 8 ]                             <--- list of bead indices
                -- fiber_dict.values => [ [0, 1], [3, 4, 5], [7, 8]  ]          <--- group bead indices of same fiber
                -- fiberpair in itertools.combinations(fiber_dict.values(), 2)  <--- iterator of 2-fiber combos
                -- beadpairs = itertools.product(*fiberpair)                    <--- all possible pairs of beads from distinct fibers
                """

                fiber_dict = defaultdict(list)
                for bond in bonds_in_nbhd:
                    for bead in bonds_group[bond]:
                        fiber_id = map_bead_to_fiber(bead)
                        fiber_dict[fiber_id].append(bead)

                all_vertex_pairs = []
                for fiberpair in itertools.combinations(fiber_dict.values(), 2):
                    beadpair = itertools.product(*fiberpair)
                    all_vertex_pairs.extend(beadpair)
                
                # for each vertex pair, determine probability of choosing it based on pair distance
                if len(all_vertex_pairs) == 0:
                    continue

                dist = []
                cum_p = 0
                for k0, k1 in all_vertex_pairs:
                    r = magnitude( np.array(pos[k0]) - np.array(pos[k1]) )
                    p = crosslink_r_dist(r)
                    dist.append(p)
                    cum_p += p

                if cum_p == 0:  # Could not make a crosslinker
                    continue

                # normalize
                prob = [p / cum_p for p in dist]

                # sample all vertex pairs without replacement
                # closer pairs more likely to be chosen according to 'prob'
                size = len(prob) - prob.count(0) # can only sample a number equivalent to non-zero entries
                pair_index_list = np.random.choice(len(all_vertex_pairs), size=size, replace=False, p=prob)

                # hoomd does not like multiple bonds at the same location!
                # so we loop through our sampled pairs until we find the first free one
                found_free_pair = False
                sample_index = 0

                while not found_free_pair:
                    if sample_index < len(pair_index_list):
                        selected_bond = all_vertex_pairs[ pair_index_list[sample_index] ]
                        sample_index += 1

                        if selected_bond not in self.crosslink_list: # found a unique unbonded vertex pair
                            found_free_pair = True
                            bead1 = np.array(pos[selected_bond[0]])
                            bead2 = np.array(pos[selected_bond[1]])
                            if crosslink_mask_flag:
                                if not mask_checker(crosslink_mask, bead1, bead2):
                                    continue
                            self.crosslink_list.append(selected_bond)
                            r0 = magnitude(bead1 - bead2)

                            # at least par.crosslink_quant_step (qstep) --> avoid 0-length crosslinkers!
                            r0_rounded = roundNearestDecimal(r0, qstep, crosslinker_rounding_digits)
                            quantized_r0 = max(r0_rounded, qstep)
                            self.crosslink_r0.append(quantized_r0)
                        
                            r0_index = self.possible_r0.index(quantized_r0)
                            self.crosslink_typeid.append(self.possible_typeid[r0_index])
                            self.crosslink_k.append(self.possible_k[r0_index])

                            self.crosslink_vertices.extend(selected_bond) # useful for computing DH
                    else:
                        break
        
        self.crosslink_types = self.possible_types
        self.bond_types.extend(self.crosslink_types)

        # done with crosslinks !
        _logger.info('')

        # Created crosslinks may be fewer than requested, e.g. due to low strand density
        try:
            _logger.info(f"Number of crosslinks requested: {len(sampled_bins)}")
        except UnboundLocalError:
            _logger.info(f"Number of crosslinks requested: 0")
        _logger.info(f"Number of crosslinks created: {len(self.crosslink_list)}")
        
        self.bonds_group.extend(self.crosslink_list)
        self.bonds_typeid.extend(self.crosslink_typeid)
        self.bonds_k.extend(self.crosslink_k)
        self.bonds_r0.extend(self.crosslink_r0)


    def addDummyBondTypes(self):
        """
        Extend bond types with a dummy bond.
        """
        self.bond_types.append("nobond")
        self.dummy_bondID = len(self.bond_types) - 1

        self.angle_types.append("noangle")
        self.dummy_angleID = len(self.angle_types) - 1

    def addDummyParticles(self,n_added_particles,ndim = 2):
        """
        Add exclusion particles as dummy particles. During the membrane updating some of these
        particles turn into membrane particles and interact with the ECM.
        """
        # placing the reserved beads in the origin
        bead_positions = [0,0,0]
        particle_type=3
        # Adding particles with the specific location
        if ndim==3:
            self.pos = np.vstack((self.pos,
                                  np.hstack((bead_positions[0]*np.ones((n_added_particles,1)),
                                             bead_positions[1]*np.ones((n_added_particles,1)),
                                             bead_positions[2]*np.ones((n_added_particles,1))))))
        elif ndim==2:
            self.pos = np.vstack((self.pos,
                                    np.hstack((bead_positions[0]*np.ones((n_added_particles,1)),
                                    bead_positions[1]*np.ones((n_added_particles,1))))))
        self.particles_typeid = np.hstack((self.particles_typeid,particle_type*np.ones(n_added_particles,dtype=int)))

    def network_from_image(self,par):
        """ enerating the position of strands using an image file.
        The darker the pixel the more probable to have a fiber.
        """

        if len(par.network_file_path)==0:
            raise RuntimeError("For using the 'file' method the path to the file should be specified via network_file_path parameter.")

        num_fibers          = par.strands
        pos_cen = np.zeros((num_fibers, 2))

        # Reading the image
        img = Image.open(par.network_file_path)

        # Checking the image aspect ratio
        if (img.width != par.box_size_x or img.height != par.box_size_y):
            _logger.warning(f'The image size ({img.width}x{img.height}) is not the same as the simulation box ({par.box_size_x}x{par.box_size_y}).')
            if abs(img.width/img.height - par.box_size_x/par.box_size_y) <= 0.1:
                _logger.warning(f'The aspect ratios are compatible. The image is resized to match the simulation box.')
                img = img.resize((par.box_size_x, par.box_size_y))
            else:
                raise RuntimeError("Please resize the image to match the simulation box.")

        # convert to RGB image if it is not so.
        if img.mode!= 'RGB':
            img=img.convert('RGB')        
        # We only use red channgels for this usage.
        # If you are using grayscale images it is not a problem.
        red_channel, _ , _ = img.split()
        img=np.asarray(red_channel)
        img = 255-img

        # Calculating the probability densities of fiber positions
        pmf_2d = img/np.sum(img[:])
        pmf_x = np.sum(img,axis=0)/np.sum(img[:])
        cmf_x = [np.sum(pmf_x[0:i+1]) for i in range(0,len(pmf_x))]

        # Generating the random positions using inverse sampling method
        U_x = np.random.uniform(0, 1, size=num_fibers)
        U_y = np.random.uniform(0, 1, size=num_fibers)

        # Generating the x-coordinates of the center of the fibers
        for j in range(num_fibers):
            # Mapping the U_x values to position by invertiing the cumulative mass function (cmf)
            p = U_x[j]
            for i in range(len(cmf_x)):
                if p<cmf_x[i]:
                    break
            if i == 0:
                cmf_i0 = 0
            else:
                cmf_i0 = cmf_x[i-1]
            cmf_i1 = cmf_x[i]
            pos_cen[j,0] = i-1 + (p - cmf_i0)/(cmf_i1-cmf_i0)

        # Generating the y-coordinates of the center of the fibers
        for j in range(num_fibers):
            # Calculaing the cumulative mass function for the y-coordinates based on the given x-coordinate
            x = pos_cen[j,0]
            x0 = np.floor(x)
            if x0 == -1:
                pmf_x_sam = pmf_2d[:,0]
            else:
                x1 = x0+1
                pmf_x_sam = (x-x0)*pmf_2d[:,int(x0)] + (x1-x)*pmf_2d[:,int(x1)]
            pmf_x_sam = pmf_x_sam /np.sum(pmf_x_sam)
            cmf_x_sam = [np.sum(pmf_x_sam[0:i+1]) for i in range(0,pmf_2d.shape[0])]
            
            # Mapping the U_y values to position by invertiing the cumulative mass function
            p = U_y[j]
            for i in range(len(cmf_x_sam)):
                if p<cmf_x_sam[i]:
                    break
            if i == 0:
                cmf_i0 = 0
            else:
                cmf_i0 = cmf_x_sam[i-1]
            cmf_i1 = cmf_x_sam[i]
            pos_cen[j,1] = i-1 + (p - cmf_i0)/(cmf_i1-cmf_i0)

        # Generating the fiber bead locations from the center locations.
        particles_per_fiber = par.beads
        l_c = par.contour_length
        pos = np.zeros((num_fibers, particles_per_fiber, 2))
        angles = np.random.uniform(0, 2*np.pi, size=num_fibers)
        for i in range(num_fibers):
            for j in range(particles_per_fiber):
                r = l_c / 2 - j * l_c / (particles_per_fiber - 1)
                pos[i,j,0] = pos_cen[i,0] + r * np.cos(angles[i])
                pos[i,j,1] = pos_cen[i,1] + r * np.sin(angles[i])

        return pos

    def generate_triangular_net(self,par):
        # Generate beads in top half of the plane
        # Assuming periodic direction along x axis and fixed in the y direction
        # Assuming par.box_size_x is a multiple of par.spring_r0
        channel_width = par.channel_width
        x_distance = par.spring_r0
        y_distance = x_distance * np.sqrt(3)/2
        n_vertical_layers = int(np.floor((par.box_size_y - channel_width)/(2*y_distance))+1)
        n_horizontal_layers = int(np.floor(par.box_size_x/x_distance))

        num_total_particles = 2*n_vertical_layers*n_horizontal_layers
        positions = np.zeros((num_total_particles,2))
        n_bead = 0

        # positions
        for i in range(n_vertical_layers):
            if (i % 2 == 1):
                horizontal_shift =  x_distance/2
            else:
                horizontal_shift = 0
            for j in range(n_horizontal_layers):
                positions[n_bead,:] = np.array([j*x_distance + horizontal_shift,channel_width/2+i* y_distance])
                n_bead += 1
        
        # mirroring the beads with respect to y=0
        for i in range(n_bead):
            positions[i+n_bead,:] = np.array([positions[i,0], -positions[i,1]])
        self.pos = positions
        self.pos[:,1] += par.box_size_y/2

        self.particles_typeid = np.zeros( num_total_particles, dtype=int ) # zero is 'free' particles

        if par.fixed_boundary:
            boundary_particles = ( abs(self.pos[:, 0]) > par.Lx ) | ( abs( self.pos[:,1] ) > par.Ly + par.box_size_y/2)
            self.particles_typeid[boundary_particles] = 1
            _logger.info("all boundary particles are fixed")
        else:
            Fixing_ratio = 0.9 # This controls what particles are fixed.
            if par.bottom_fixed:
                boundary_particles = ( self.pos[:,1] < -par.Ly * Fixing_ratio + par.box_size_y/2) 
                self.particles_typeid[boundary_particles] = 1
                _logger.info("bottom particles are fixed")
            if par.top_fixed:
                boundary_particles = ( self.pos[:,1] > par.Ly * Fixing_ratio + par.box_size_y/2)
                self.particles_typeid[boundary_particles] = 1
                _logger.info("top particles are fixed")

        # bonds
        n_bead = 0
        for i in range(n_vertical_layers):
            if i % 2:
                index_shift = n_horizontal_layers
            else:
                index_shift = n_horizontal_layers+1
            for j in range(n_horizontal_layers):
                # -- shaped bonds
                if j>0:
                    self.bonds_group.append([n_bead-1,n_bead])
                if j==n_horizontal_layers-1:
                    self.bonds_group.append([n_bead-j,n_bead])
                if i>0:
                    # / shaped bonds
                    if (i % 2==0 and j==0):
                        self.bonds_group.append([n_bead-1,n_bead])
                    else:
                        self.bonds_group.append([n_bead-index_shift,n_bead])
                    # \ shaped bonds
                    if (i % 2 == 1 and j == n_horizontal_layers-1):
                        self.bonds_group.append([n_bead-2*n_horizontal_layers+1,n_bead])
                    else:
                        self.bonds_group.append([n_bead-index_shift+1,n_bead])
                n_bead += 1

        # mirroring the bonds
        n_bonds = len(self.bonds_group)
        for i in range(n_bonds):
            self.bonds_group.append([self.bonds_group[i][0]+n_bead,self.bonds_group[i][1]+n_bead])

        self.bonds_typeid = [0] * len(self.bonds_group)
        self.bonds_k = [par.spring_k] * len(self.bonds_group)
        self.bonds_r0 = [par.spring_r0] * len(self.bonds_group)

        # This is a hack to skip errors elsewhere
        self.angles_group = np.empty( shape=(1, 3), dtype=int)
        self.angles_group[0,0]=0
        self.angles_group[0,1]=1
        self.angles_group[0,2]=2
        self.angles_typeid = [0]
        self.angle_types_k = [0]
        self.angle_types_t0 = [np.pi]

        self.possible_r0=[par.spring_r0]
        self.possible_typeid = [0]
        self.possible_types  = ['bond']
        self.possible_k      = [par.spring_k]

    def generate_3d_net_from_file(self, par):
        """ A short explanation of the format of the input files:
        - vertices file: Each line contains (at least) three numbers seperated by any whitespace character.
            These data corrspond to the x, y and z coordinates of a vertex.  The line number corresponds to a zero-based vertex id.
        - partners file: Each line contains (at least) two numbers seperated by any whitespace character.
                These data correspond to the indices of the vertices that are connected by an edge. Any information after the first two numbers is ignored.
        """

        vertices_file = par.vertex_file_path
        partners_file = par.partner_file_path

        # Load vertices from the vertices file
        try:
            vertices = np.loadtxt(vertices_file,usecols=[0, 1, 2], dtype=float)
        except Exception as e:
            raise RuntimeError(f'Unable to load vertices from file: {vertices_file}')

        # Loading the edges from the partners file
        try:
            partners = np.loadtxt(partners_file,usecols=[0, 1], dtype=int)
        except Exception as e:
            raise RuntimeError(f'Unable to load partners from file: {partners_file}')

        # This is a method for limiting the network to a specific thickness in the center
        thickness =50
        if np.isfinite(thickness):
            remove_ids = []
            renumber_dict = {}
            for i in range(partners.shape[0]):
                if abs(vertices[partners[i,0],2])> thickness and abs(vertices[partners[i,1],2])> thickness:
                    remove_ids.append(i)
            partners = np.delete(partners,remove_ids,axis=0)

            # Making a unique list of numbers that remain in the partners array
            unique_ids = np.unique(partners)

            new_id = 0
            for old_id in range(vertices.shape[0]):
                if old_id in unique_ids:
                    renumber_dict[old_id] = new_id
                    new_id += 1
            vertices = vertices[unique_ids,:]

            # Renumbering the partners
            for i in range(partners.shape[0]):
                partners[i,0] = renumber_dict[partners[i,0]]
                partners[i,1] = renumber_dict[partners[i,1]]

        # Get vertex positions for each partner
        pos1 = vertices[partners[:, 0]]
        pos2 = vertices[partners[:, 1]]

        # Compute vector conecting the two vertices
        vectors = pos2 - pos1

        # Apply minimum image convention for PBC
        vectors[:, 0] -= np.where(vectors[:, 0] > 0.5 * par.box_size_x, par.box_size_x, 0)
        vectors[:, 0] += np.where(vectors[:, 0] < -0.5 * par.box_size_x, par.box_size_x, 0)
        vectors[:, 1] -= np.where(vectors[:, 1] > 0.5 * par.box_size_y, par.box_size_y, 0)
        vectors[:, 1] += np.where(vectors[:, 1] < -0.5 * par.box_size_y, par.box_size_y, 0)
        vectors[:, 2] -= np.where(vectors[:, 2] > 0.5 * par.box_size_y, par.box_size_y, 0)  # Assuming par.box_size_y is the correct dimension for z
        vectors[:, 2] += np.where(vectors[:, 2] < -0.5 * par.box_size_y, par.box_size_y, 0) # Assuming par.box_size_y is the correct dimension for z

        # Compute distances
        distances = np.linalg.norm(vectors, axis=1)

        # Key is (min, max) to make edge order-independent
        edge_dict = {(min(a, b), max(a, b)): d for (a, b), d in zip(partners, distances)}

        # Inserting the vertices into the pos array
        pos = []
        for vertex in vertices:
            pos.append(vertex)

        # Adding beads along the edges
        for (a, b), d in edge_dict.items():
            num_beads = int(np.floor(d / par.spring_r0)) # TODO: This should be revised.
            for i in range(1,num_beads):
                bead_pos = vertices[a] + (i / num_beads) * (pbc_correction(vertices[b] - vertices[a],[par.box_size_x,par.box_size_x,par.box_size_x]))
                pos.append(bead_pos)
        pos = np.array(pos)
        
        # Make sure all positions are within the box
        pos[:, 0] -= np.where(pos[:, 0]> 0.5 * par.box_size_x, par.box_size_x, 0)
        pos[:, 0] += np.where(pos[:, 0]<-0.5 * par.box_size_x, par.box_size_x, 0)
        pos[:, 1] -= np.where(pos[:, 1]> 0.5 * par.box_size_y, par.box_size_y, 0)
        pos[:, 1] += np.where(pos[:, 1]<-0.5 * par.box_size_y, par.box_size_y, 0)
        pos[:, 2] -= np.where(pos[:, 2]> 0.5 * par.box_size_y, par.box_size_y, 0)  # Assuming par.box_size_y is the correct dimension for z
        pos[:, 2] += np.where(pos[:, 2]<-0.5 * par.box_size_y, par.box_size_y, 0) # Assuming par.box_size_y is the correct dimension for z

        # Bond generation
        self.bonds_group = []
        particle_id = vertices.shape[0]
        for (a, b), d in edge_dict.items(): # Using the same order as the loop for positions.
            num_beads = int(np.floor(d / par.spring_r0)) # TODO: This should be revised with a more fine-tuned bining algorithm
            if num_beads >= 2:
                for i in range(1,num_beads):
                    if i == 1:
                        self.bonds_group.append([a, particle_id])
                    else:
                        self.bonds_group.append([particle_id-1, particle_id])
                    if i == num_beads-1:
                        self.bonds_group.append([b, particle_id])
                    particle_id += 1
            else:
                self.bonds_group.append([a, b])
        
        num_total_particles = particle_id

        self.pos = pos.reshape( (num_total_particles, 3))

        self.particles_typeid = np.zeros( num_total_particles, dtype=int ) # 0 is the id for type 'free'

        # Fixing particles in the top and bottom of the box
        if np.isfinite(thickness):
            unfixed_thickness = 0.9 * thickness 
            boundary_particles = ( abs(self.pos[:, 2]) > unfixed_thickness )
            self.particles_typeid[boundary_particles] = 1
            _logger.info(f'Fixing {np.sum(boundary_particles)} particles in the top and bottom of the box.')

        self.bonds_typeid = [0] * len(self.bonds_group)
        self.bonds_k = [par.spring_k] * len(self.bonds_group)
        self.bonds_r0 = [par.spring_r0] * len(self.bonds_group)

        ### Angle generation
        self.angles_group = []
        self.angles_typeid = []

        # initiating a dictionary for nodes adjacent to verteces
        vertex_adjacent_beads={}
        for i in range(vertices.shape[0]):
            vertex_adjacent_beads[i]=[]

        # Angles along the fibers
        particle_id = vertices.shape[0]
        for (a, b), d in edge_dict.items(): # Using the same order as the loop for positions.
            num_beads = int(np.floor(d / par.spring_r0)) # TODO: This should be revised with a more fine-tuned bining algorithm
            if num_beads >= 2:
                for i in range(1,num_beads):
                    if num_beads == 2:
                        self.angles_group.append([a, particle_id, b])
                        vertex_adjacent_beads[a].append(particle_id)
                        vertex_adjacent_beads[b].append(particle_id)
                    else:
                        if i == 1:
                            self.angles_group.append([a, particle_id, particle_id+1])
                            vertex_adjacent_beads[a].append(particle_id)
                        elif i == num_beads-1:
                            self.angles_group.append([particle_id-1, particle_id, b])
                            vertex_adjacent_beads[b].append(particle_id)
                        else:
                            self.angles_group.append([particle_id-1, particle_id, particle_id+1])
                    self.angles_typeid.append(0)
                    particle_id += 1
            else:
                vertex_adjacent_beads[a].append(b)
                vertex_adjacent_beads[b].append(a)

        # Adding angles for verteces
        for i in range(vertices.shape[0]):
            adj_list = vertex_adjacent_beads[i]
            for j in range(0,len(adj_list)):
                adj_id_j = adj_list[j]
                for k in range(j+1,len(adj_list)):
                    adj_id_k= adj_list[k]
                    # Adding angle groups
                    self.angles_group.append([adj_id_j, i, adj_id_k])
                    # Calculating the angle value
                    vec1 = self.pos[adj_id_j]-self.pos[i]
                    vec1 = pbc_correction(vec1,[par.box_size_x,par.box_size_x,par.box_size_x])
                    vec2 = self.pos[adj_id_k]-self.pos[i]
                    vec2 = pbc_correction(vec2,[par.box_size_x,par.box_size_x,par.box_size_x])
                    angle = np.arccos(np.dot(vec1,vec2)/np.linalg.norm(vec1)/np.linalg.norm(vec2))
                    if np.isnan(angle):
                        if np.dot(vec1,vec2) > 0:  # vectors are parallel
                            angle = 0
                        else:  # vectors are anti-parallel
                            angle = np.pi
                    # Setting the angle type based on a binning dividing the range into 11 intervals
                    angle_type = np.round((np.pi-angle)/np.pi*10) # chosen such that type 0 corresponds to straight connections
                    self.angles_typeid.append(angle_type)
        self.angle_types_k = [par.bend_k] + [par.bend_k*1000]*10
        self.angle_types_t0 = [np.pi * i/10 for i in range(10,-1,-1)]

        # adding info to avoid errors for now
        self.possible_r0=[i*par.spring_r0/10 for i in range(1,10)]
        self.possible_typeid = [i+1 for i in range(len(self.possible_r0))]
        self.possible_types  = ['crosslink_' + str(i) for i in self.possible_typeid]
        self.possible_k      = [par.crosslink_k]*len(self.possible_r0)
def generate_network(par):
    """
    Instantiates a Network object and populates it based on the parameter file 'par'. 
    1. Define positions and connectivity of beads for the polymer network
    2. Define crosslink locations
    Returns the Network object.
    """

    net = Network()
    
    ndim=2 # default value
    if par.network_type == "3D":
        net.generate_3d_net_from_file(par)
        ndim=3
    elif par.network_type == "triangular":
        net.generate_triangular_net(par)
    else:
        net.build_strands(par)
        if par.crosslink_method == "random":
            net.distribute_crosslinkers(par)
        elif par.crosslink_method == "max_distance":
            net.max_distance_crosslinker(par)
        net.addDummyBondTypes()
    if par.volume_exclusion_enabled:
        net.addDummyParticles(par.max_membrane_beads,ndim=ndim)        
    return net


def map_bead_to_bonds(bead, par):
    """
    map id of a bead to a list of bondids which contain said bead
    """
    beads = par.beads
    out = []
    k = bead % beads
    q = (bead - k) // beads
    if k > 0:  # bead is not a left end bead
        out.append(q*(beads-1) + k - 1)
    if k != beads - 1:  # bead is not a right end bead
        out.append(q*(beads-1) + k)
    return out



def map_bead_to_angle(bead, par):
    """
    map id of a bond to a list of angleid
    """
    out = []
    k = bead % par.beads
    q = (bead - k) // par.beads
    if k != par.beads - 1 and k != par.beads - 2:
        out.append(q*(par.beads-2) + k)
    if k != 0 and k != par.beads - 1:
        out.append(q*(par.beads-2) + k - 1)
    if k > 1:
        out.extend([q*(par.beads-2) + k - 2])
    return out

def pbc_correction(vector,box_size):
    for dim in range(3):
        if vector[dim] > 0.5* box_size[dim]:
            vector[dim] -= box_size[dim]
        elif vector[dim] < - 0.5* box_size[dim]:
            vector[dim] += box_size[dim]
    return vector
