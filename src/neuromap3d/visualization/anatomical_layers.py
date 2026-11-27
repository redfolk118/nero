"""Anatomical layers: predefined combinations of structures."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..core.project import StructureKind

__all__ = [
    "LayerPreset",
    "LAYER_PRESETS",
    "layers_of_preset",
    "apply_preset",
    "ViewMode",
    "VIEW_MODES",
    "apply_view_mode",
]


@dataclass(frozen=True)
class LayerPreset:
    """A named combination of visible structures."""

    key: str
    label: str
    kinds: tuple[StructureKind, ...]
    opacities: dict[StructureKind, float] = None  # type: ignore[assignment]

    def opacity_for(self, kind: StructureKind, default: float) -> float:
        if not self.opacities:
            return default
        return self.opacities.get(kind, default)


LAYER_PRESETS: tuple[LayerPreset, ...] = (
    LayerPreset(
        key="skin",
        label="1. Только внешняя поверхность головы",
        kinds=(StructureKind.SKIN,),
    ),
    LayerPreset(
        key="skin_skull",
        label="2. Внешняя поверхность и череп",
        kinds=(StructureKind.SKIN, StructureKind.SKULL),
    ),
    LayerPreset(
        key="meninges",
        label="3. Череп и мозговые оболочки",
        kinds=(StructureKind.SKULL, StructureKind.DURA, StructureKind.ARACHNOID, StructureKind.PIA),
    ),
    LayerPreset(
        key="brain",
        label="4. Головной мозг",
        kinds=(
            StructureKind.CEREBRAL_LEFT,
            StructureKind.CEREBRAL_RIGHT,
            StructureKind.GRAY_MATTER,
            StructureKind.WHITE_MATTER,
            StructureKind.CEREBELLUM,
            StructureKind.BRAINSTEM,
        ),
    ),
    LayerPreset(
        key="full",
        label="5. Полная анатомическая модель",
        kinds=tuple(StructureKind),
    ),
)


def layers_of_preset(preset: LayerPreset) -> tuple[StructureKind, ...]:
    """Structures belonging to a preset."""
    return preset.kinds


def apply_preset(project, preset: LayerPreset) -> None:
    """Show the structures of the preset and hide the others."""
    for structure in project.structures:
        structure.visible = structure.kind in preset.kinds


class ViewMode(str, Enum):
    """The modes of the visualisation of the reconstructed model."""

    #: One structure at a time.
    INDIVIDUAL = "individual"
    #: All structures together.
    COMBINED = "combined"
    #: The mask of a structure over the original MRI.
    MRI_OVERLAY = "mri_overlay"
    #: The three anatomical slice planes.
    SLICE_INSPECTION = "slice_inspection"

    @property
    def label(self) -> str:
        return {
            ViewMode.INDIVIDUAL: "Отдельные структуры",
            ViewMode.COMBINED: "Совместная модель",
            ViewMode.MRI_OVERLAY: "Наложение на МРТ",
            ViewMode.SLICE_INSPECTION: "Просмотр срезов",
        }[self]


#: The available view modes.
VIEW_MODES: tuple[ViewMode, ...] = (
    ViewMode.INDIVIDUAL,
    ViewMode.COMBINED,
    ViewMode.MRI_OVERLAY,
    ViewMode.SLICE_INSPECTION,
)


def apply_view_mode(
    project,
    mode: ViewMode,
    *,
    selected: str | None = None,
) -> list[str]:
    """Switch the visualisation into one of the modes.

    Parameters
    ----------
    project:
        The project whose structures are shown.
    mode:
        The mode to switch to.
    selected:
        The key of the structure that is shown in the individual mode.

    Returns
    -------
    list
        The keys of the structures that are visible afterwards.
    """
    visible: list[str] = []
    for structure in project.structures:
        if mode is ViewMode.INDIVIDUAL:
            structure.visible = bool(selected) and structure.key == selected
        elif mode is ViewMode.COMBINED:
            structure.visible = True
        elif mode is ViewMode.MRI_OVERLAY:
            # Only the selected structure is shown; the MRI is drawn behind it.
            structure.visible = bool(selected) and structure.key == selected
        else:
            # The slice planes are drawn by the viewer itself; the model stays
            # visible so that the position of the planes can be judged.
            structure.visible = True
        if structure.visible:
            visible.append(structure.key)
    return visible
