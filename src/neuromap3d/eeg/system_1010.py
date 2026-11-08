"""Extended 10-10 electrode system.

The 10-10 system extends the 10-20 arrangement with additional positions
(AF, FT, FC, TP, CP, PO and the extreme rows F9/F10, T9/T10, P9/P10, O9/O10)
so that the electrode density is 10 % of the head circumference everywhere.
"""

from __future__ import annotations

import numpy as np

from .electrode_system import ElectrodeSystem, load_template

__all__ = ["System1010"]


class System1010(ElectrodeSystem):
    """The extended 10-10 electrode system."""

    name = "10-10"
    label = "Расширенная система 10-10"

    #: positions of the 10-10 system (the legacy T3/T4/T5/T6 aliases are
    #: omitted because they duplicate T7/T8/P7/P8)
    measurement: tuple[str, ...] = (
        "Fp1", "Fpz", "Fp2",
        "AF9", "AF7", "AF5", "AF3", "AF1", "AFz", "AF2", "AF4", "AF6", "AF8", "AF10",
        "F9", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8", "F10",
        "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10",
        "T9", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T10",
        "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "TP10",
        "P9", "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", "P10",
        "PO9", "PO7", "PO5", "PO3", "PO1", "POz", "PO2", "PO4", "PO6", "PO8", "PO10",
        "O1", "Oz", "O2", "O9", "Iz", "O10",
    )
    references: tuple[str, ...] = ("M1", "M2", "A1", "A2")
    grounds: tuple[str, ...] = ("GND",)

    def template_positions(self) -> dict[str, np.ndarray]:
        template = load_template()
        positions = template.positions(list(self.measurement))
        for name in self.references:
            if name in template.electrodes:
                positions[name] = template.electrodes[name].copy()
        fpz = template.electrodes["Fpz"]
        nasion = template.fiducials["nasion"]
        direction = fpz - nasion
        norm = float(np.linalg.norm(direction))
        if norm > 1e-6:
            direction = direction / norm
        positions["GND"] = fpz + 0.10 * norm * direction
        return positions
