"""Tests of the electrode systems and the reference template."""

from __future__ import annotations

import numpy as np
import pytest

from neuromap3d.eeg.electrode_system import ElectrodeSystem, get_system, load_template


def test_template_contains_the_1020_positions():
    template = load_template()
    for name in ("Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3",
                 "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2"):
        assert name in template.electrodes


def test_template_fiducials_are_sane():
    template = load_template()
    nasion = template.fiducials["nasion"]
    lpa = template.fiducials["lpa"]
    rpa = template.fiducials["rpa"]
    # the left preauricular point has a negative x coordinate in RAS
    assert lpa[0] < 0 < rpa[0]
    assert nasion[1] > lpa[1]


def test_system_1020_membership():
    system = get_system("10-20")
    assert len(system.measurement) == 21
    assert "Cz" in system.measurement
    assert system.kind_of("A1") == "reference"
    assert system.kind_of("GND") == "ground"
    assert system.kind_of("Cz") == "measurement"


def test_system_1010_is_a_superset():
    system20 = get_system("10-20")
    system1010 = get_system("10-10")
    assert set(system20.measurement).issubset(set(system1010.measurement))


def test_hemisphere_classification():
    assert ElectrodeSystem.hemisphere_of("Fp1") == "left"
    assert ElectrodeSystem.hemisphere_of("Fp2") == "right"
    assert ElectrodeSystem.hemisphere_of("Fz") == "midline"
    assert ElectrodeSystem.hemisphere_of("Cz") == "midline"
    assert ElectrodeSystem.hemisphere_of("T7") == "left"
    assert ElectrodeSystem.hemisphere_of("T8") == "right"


def test_unknown_system_raises():
    with pytest.raises(ValueError):
        get_system("16-32")


def test_template_positions_are_finite():
    system = get_system("10-20")
    positions = system.template_positions()
    assert set(positions) >= set(system.all_names())
    for value in positions.values():
        assert np.all(np.isfinite(value))
        assert np.linalg.norm(value) > 1.0
