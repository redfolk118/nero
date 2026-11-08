"""Regenerate the reference 10-20/10-10 electrode template.

The template is taken from the MNE-Python ``standard_1020`` montage (the
Colin27 derived positions of the international 10-10 system, including the
10-20 subset) and stored as JSON in ``neuromap3d/data/templates``.

Usage::

    python tools/build_template.py

The script requires MNE-Python; it is a development helper and is not needed
at runtime - the generated JSON file is shipped with the package.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

TARGET = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "neuromap3d"
    / "data"
    / "templates"
    / "standard_1020.json"
)

#: The 21 positions of the international 10-20 system.
SYSTEM_1020 = [
    "Fp1", "Fpz", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]


def main() -> None:
    warnings.filterwarnings("ignore")
    import mne

    montage = mne.channels.make_standard_montage("standard_1020")
    positions = montage.get_positions()
    ch_pos = positions["ch_pos"]

    def _mm(value) -> list[float]:
        return [round(float(v) * 1000.0, 4) for v in value]

    data = {
        "name": "standard_1020",
        "description": (
            "Стандартная схема 10-20 (и расширение 10-10) в системе координат "
            "RAS (поверхностные координаты МРТ), единицы - мм."
        ),
        "source": "MNE-Python montage 'standard_1020' (Colin27)",
        "unit": "mm",
        "frame": "RAS",
        "system_1020": SYSTEM_1020,
        "fiducials": {
            "nasion": _mm(positions["nasion"]),
            "lpa": _mm(positions["lpa"]),
            "rpa": _mm(positions["rpa"]),
        },
        "electrodes": {name: _mm(value) for name, value in ch_pos.items()},
    }

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    print(f"written: {TARGET} ({len(data['electrodes'])} positions)")


if __name__ == "__main__":
    main()
