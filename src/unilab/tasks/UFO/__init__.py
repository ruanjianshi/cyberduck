"""UFO (RoboParty Lab) for UniLab on the pi_plus humanoid.

A modular port of the RoboParty UFO framework with multiple behavior-foundation
designs under one shared environment/observation/training stack:

- ``algorithms.fb_cpr_aux``: UFO FB-CPR-Aux baseline (shared critic default);
- ``algorithms.tech``: UFO TeCH temporal-distance representation;
- ``algorithms.ibfm``: I-BFM interaction design (LOGO hindsight objective);
- ``algorithms.pbfm``: P-BFM perceptive components (depth CNN-GRU, ERI/QV
  context; requires a depth-enabled task for full training).

The pi_plus task (``PiPlusUFO``) uses the 22-DoF pi_plus robot, 117 reference
motions, and the UFO observation/action contract.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
