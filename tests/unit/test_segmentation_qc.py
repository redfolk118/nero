"""The control of the masks and the report of the segmentation."""

from __future__ import annotations

import pytest
import SimpleITK as sitk

from neuromap3d.core.project import Project, Structure, StructureKind
from neuromap3d.export.segmentation_report import (
    build_segmentation_report,
    segmentation_report_markdown,
)
from neuromap3d.mri.preprocessing import compute_head_mask
from neuromap3d.segmentation.brain import segment_brain
from neuromap3d.segmentation.masks import MaskStatus, validate_mask, validate_masks
from neuromap3d.segmentation.qc import build_qc_report
from neuromap3d.segmentation.skull import segment_skull

from phantoms import make_phantom_image_with_neck


def _build_masks():
    image = make_phantom_image_with_neck()
    head_mask = compute_head_mask(image)
    brain = segment_brain(image, head_mask)
    skull = segment_skull(image, head_mask, brain.brain_mask)
    return image, brain, skull, {
        "skin": head_mask,
        "skull": skull.mask,
        "brain": brain.brain_mask,
        "cerebrum": brain.cerebrum,
        "gray_matter": brain.gray_matter,
        "white_matter": brain.white_matter,
        "cerebellum": brain.cerebellum,
        "brainstem": brain.brainstem,
        "spinal_cord": brain.spinal_cord,
    }


def test_every_mandatory_check_is_reported() -> None:
    """The control has to report all the values of the specification."""
    image, _brain, _skull, masks = _build_masks()

    validation = validate_mask(
        masks["brain"],
        image,
        "brain",
        other_masks=masks,
        confidence=0.8,
    )

    assert validation.volume_cm3 > 0.0
    assert validation.n_components >= 1
    assert validation.surface_area_mm2 > 0.0
    assert validation.bounding_box[1][2] > validation.bounding_box[0][2]
    assert validation.confidence == pytest.approx(0.8)
    assert isinstance(validation.warnings, list)


def test_the_status_is_one_of_three_values() -> None:
    image, _brain, _skull, masks = _build_masks()

    validation = validate_mask(masks["brain"], image, "brain", other_masks=masks)

    assert validation.status in {MaskStatus.PASS, MaskStatus.WARNING, MaskStatus.FAIL}


def test_an_overlap_with_the_brain_is_detected() -> None:
    """The control has to notice that two masks intersect."""
    image, brain, _skull, masks = _build_masks()

    # The skull must not overlap the brain; a mask that lies completely
    # inside the brain has to be reported.
    inside = sitk.And(brain.brain_mask, brain.brain_mask)

    validation = validate_mask(
        inside, image, "skull", other_masks={"brain": brain.brain_mask}
    )

    assert validation.status == MaskStatus.FAIL
    assert any("пересекается" in message for message in validation.errors)


def test_a_mask_outside_the_volume_is_detected() -> None:
    """The control has to notice a mask with a foreign geometry."""
    image, brain, _skull, masks = _build_masks()

    other = sitk.Image(image)
    other.SetSpacing((7.0, 7.0, 7.0))
    other.SetOrigin((500.0, 500.0, 500.0))

    validation = validate_mask(other, image, "brain")

    assert validation.status == MaskStatus.FAIL
    assert any(
        "шаг" in message.lower() or "размер" in message.lower()
        for message in validation.errors
    )


def test_the_control_of_all_masks_produces_a_report() -> None:
    image, brain, _skull, masks = _build_masks()

    validations = validate_masks(
        masks,
        image,
        confidences={"brain": 0.8},
        structure_status={"cerebellum": "estimated"},
    )
    report = build_qc_report(validations, algorithm="morphological")

    assert report.structures
    assert report.overall_status in {MaskStatus.PASS, MaskStatus.WARNING, MaskStatus.FAIL}
    text = report.summary()
    assert "контроля качества" in text
    for structure in report.structures:
        assert structure.volume_cm3 >= 0.0
        assert structure.n_components >= 0


def test_the_report_contains_the_required_information() -> None:
    """The report has to contain everything the specification demands."""
    image, brain, _skull, masks = _build_masks()
    project = Project(name="test")
    project.settings["segmentation"] = {
        "algorithm": "morphological",
        "backend_version": "1.0",
        "parameters": {"erode_radius_mm": 9.0},
    }
    project.add_structure(
        Structure(key="brain", kind=StructureKind.CEREBRAL_LEFT, confidence=0.8)
    )
    project.add_structure(
        Structure(
            key="cerebellum",
            kind=StructureKind.CEREBELLUM,
            confidence=0.5,
            status="estimated",
        )
    )
    project.warnings.append("Тестовое предупреждение")

    validations = validate_masks(masks, image)
    qc = build_qc_report(
        validations, algorithm="morphological", backend_version="1.0"
    ).to_dict()

    report = build_segmentation_report(project, masks, qc, analyses={})
    text = segmentation_report_markdown(report)

    # the algorithm, the backend version and the parameters
    assert report["algorithm"] == "morphological"
    assert report["backend_version"] == "1.0"
    # the volume and the number of components of every structure
    entry = next(e for e in report["structures"] if e["key"] == "brain")
    assert entry["volume_cm3"] > 0.0
    assert entry["n_components"] >= 1
    # the result of the mask control
    assert report["mask_control"]["structures"]
    # the warnings
    assert "Тестовое предупреждение" in report["warnings"]
    # the manual corrections
    assert "manual_corrections" in report
    # the reliability of the segmentation
    assert "confidence" in entry
    assert "Отчёт сегментации" in text


def test_the_report_contains_the_cut_coordinates_in_scanner_ras() -> None:
    """The plane of the cut has to be reported in the scanner frame."""
    from neuromap3d.segmentation.neck import analyze_neck

    image, brain, _skull, masks = _build_masks()
    analysis = analyze_neck(masks["skin"], image)
    assert analysis.cut_position_mm is not None

    project = Project(name="test")
    report = build_segmentation_report(
        project,
        analyses={
            "head_neck": {
                **analysis.to_dict(),
                "scanner_ras_mm": [1.0, 2.0, float(analysis.cut_position_mm)],
            }
        },
    )

    cut = report["cut_planes"]["head_neck_cut"]
    assert cut["scanner_ras_mm"] == [1.0, 2.0, float(analysis.cut_position_mm)]
    assert report["removed_volume_mm3"]["head_neck_cut"] >= 0.0
