# Surface Force Model

This repository contains an implementation of the **surface force model** - a coupling interface between the cellular Potts model and bead-spring extracellular matrix simulation.

It is associated to the preprint:

**Modelling the push and pull of bidirectional cell-matrix mechanics in confined cell migration**

by authors **Saber Shakibi** and **Erika Tsingos**

[https://doi.org/10.64898/2026.11.29.770023](https://www.biorxiv.org/content/10.64898/2026.11.29.770023v1)

---
For the cellular Potts model implementation, we make use of a version of [Tissue Simulation Toolkit 2.0](https://github.com/mathbioleiden/Tissue-Simulation-Toolkit) which is included in the repository for convenience.
For the bead-spring extracellular matrix simulation, we use the molecular dynamics package [HOOMD-blue](https://github.com/glotzerlab/hoomd-blue). Software components are bridged using [MUSCLE3](https://github.com/multiscale/muscle3).

The included project MakeFile contains build instructions for all of these components.

For any questions/concerns, either [report an issue](https://github.com/ComputationalAnimalDevelopment/TST_surface_force_model/issues) or contact the authors:
* e.tsingos _AT_ uu.nl
* s.shakibi _AT_ uu.nl
