"""Anatomical layers: predefined combinations of structures."""

from __future__ import annotations

from dataclasses import dataclass

from ..core.project import StructureKind

__all__ = ["LayerPreset", "LAYER_PRESETS", "layers_of_preset", "apply_preset"]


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
