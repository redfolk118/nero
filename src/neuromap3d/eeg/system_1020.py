"""International 10-20 system.

The reference positions are taken from the template shipped with the package
(see :mod:`neuromap3d.eeg.electrode_system`), which reproduces the standard
10-20 geometry derived from the anatomical landmarks (nasion, inion and the
preauricular points).

Besides the 21 measurement positions of the 10-20 system, the optional
reference electrodes A1/A2 (earlobes) and M1/M2 (mastoids) and a frontal
ground electrode are provided.
"""

from __future__ import annotations

import numpy as np

from .electrode_system import ElectrodeSystem, load_template

__all__ = ["System1020"]


class System1020(ElectrodeSystem):
    """The international 10-20 electrode system."""

    name = "10-20"
    label = "Международная система 10-20"

    #: the 21 positions of the 10-20 system
    measurement: tuple[str, ...] = (
        "Fp1", "Fpz", "Fp2",
        "F7", "F3", "Fz", "F4", "F8",
        "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8",
        "O1", "Oz", "O2",
    )
    references: tuple[str, ...] = ("A1", "A2")
    grounds: tuple[str, ...] = ("GND",)

    def template_positions(self) -> dict[str, np.ndarray]:
        template = load_template()
        positions = template.positions(list(self.measurement))
        for name in self.references:
            if name in template.electrodes:
                positions[name] = template.electrodes[name].copy()
        # The ground electrode is placed on the forehead, slightly in front
        # of Fpz, which is the usual practical arrangement.  The offset is
        # small so that the position stays close to the scalp surface.
        fpz = template.electrodes["Fpz"]
        nasion = template.fiducials["nasion"]
        direction = fpz - nasion
        norm = float(np.linalg.norm(direction))
        if norm > 1e-6:
            direction = direction / norm
        positions["GND"] = fpz + 0.10 * norm * direction
        return positions
