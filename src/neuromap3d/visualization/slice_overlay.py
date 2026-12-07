"""Reslice anatomical labels in the physical LPS frame of the MRI viewer."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from ..segmentation.charm import TISSUE_MAP_KEY
from ..segmentation.freesurfer_results import MAPS

CHARM_LABELS = {
    "white_matter": (1,), "gray_matter": (2,), "csf": (3,), "skull": (4, 7, 8),
    "skin": (5,), "scalp": (5,), "brain": (1, 2),
}
_MAP_ORDER = (TISSUE_MAP_KEY, *MAPS)
_LEGACY = "masks"


def _sample_labels(image, reference):
    if image.IsSameImageGeometryAs(reference):
        return sitk.GetArrayFromImage(image)
    return sitk.GetArrayFromImage(sitk.Resample(
        image, reference, sitk.Transform(), sitk.sitkNearestNeighbor
    ))


class SliceOverlay:
    def __init__(self, reference: sitk.Image, paths: dict, structures) -> None:
        self.reference = reference
        self.structures = structures
        self.has_mri = True
        array = sitk.GetArrayViewFromImage(reference)
        step = max(1, array.size // 100_000)
        low, high = np.nanpercentile(array.ravel()[::step], (1, 99))
        self.low = float(low)
        self.width = max(float(high - low), 1e-8)
        self.maps = {}
        self.errors = []
        self._legacy_ids = {}
        for key in _MAP_ORDER:
            if key in paths:
                try:
                    self.maps[key] = _sample_labels(sitk.ReadImage(paths[key]), reference)
                except RuntimeError as error:
                    self.errors.append(f"{key}: {error}")
        charm_map = self.maps.get(TISSUE_MAP_KEY)
        self.charm_labels = set(np.unique(charm_map).tolist()) if charm_map is not None else set()
        if not self.maps:
            self._load_binary_masks(paths)

    def _load_binary_masks(self, paths):
        # The composite is for display only. Broad masks are painted first so
        # that individual structures remain distinguishable on the section.
        broad = {"skin": 0, "brain": 1, "brain_left": 2, "brain_right": 2}
        structures = sorted(self.structures, key=lambda s: broad.get(s.key, 3))
        labels = None
        for structure in structures:
            path = paths.get(structure.mask_key)
            if path is None or structure.label_value is not None:
                continue
            try:
                mask = _sample_labels(sitk.ReadImage(path), self.reference)
            except RuntimeError as error:
                self.errors.append(f"{structure.key}: {error}")
                continue
            if labels is None:
                labels = np.zeros(mask.shape, dtype=np.uint16)
            value = len(self._legacy_ids) + 1
            self._legacy_ids[structure.key] = value
            labels[mask != 0] = value
        if labels is not None:
            self.maps[_LEGACY] = labels

    def _color_tables(self, source, visible_only, isolated, anatomy_only):
        if source == "mri":
            return []
        tables = {key: {} for key in self.maps}
        for structure in self.structures:
            if (visible_only and not structure.visible) or (isolated and structure.key != isolated):
                continue
            if anatomy_only and not isolated and structure.key == "brain":
                continue
            if structure.mask_key == TISSUE_MAP_KEY and structure.label_value is not None:
                targets = [(TISSUE_MAP_KEY, (structure.label_value,))]
            elif structure.label_value is not None:
                # aparc+aseg and aseg share deep labels, while the cortex is
                # subdivided only in aparc+aseg.
                targets = [(key, (structure.label_value,)) for key in MAPS]
            elif structure.key in self._legacy_ids:
                targets = [(_LEGACY, (self._legacy_ids[structure.key],))]
            else:
                targets = [(TISSUE_MAP_KEY, CHARM_LABELS.get(structure.key, ()))]
            for key, values in targets:
                if key in tables:
                    for value in values:
                        alpha = min(0.75, structure.opacity) if visible_only else 1.0
                        tables[key][value] = (*structure.color, alpha)
        if source == "freesurfer":
            keys = ("fs_aparc_aseg", "fs_aseg")
        elif source == TISSUE_MAP_KEY:
            keys = (TISSUE_MAP_KEY,)
        elif source == _LEGACY:
            keys = (_LEGACY,)
        else:
            keys = (TISSUE_MAP_KEY, "fs_aseg", "fs_aparc_aseg", _LEGACY)
        return [(key, tables[key]) for key in keys if key in tables]

    def colors(self, axis, index, *, source=None, opacity=1.0, visible_only=True,
               anatomy_only=False, isolated=None) -> np.ndarray:
        """Return one oriented slice in z/y/x order, with RGB or RGBA pixels."""
        array_axis = 2 - axis
        intensity = np.take(sitk.GetArrayViewFromImage(self.reference), [index], axis=array_axis)
        if anatomy_only:
            rgba = np.zeros((*intensity.shape, 4), dtype=np.float32)
            rgb = rgba[..., :3]
        else:
            gray = np.clip(np.nan_to_num((intensity - self.low) / self.width), 0.0, 1.0)
            rgb = np.repeat(gray[..., np.newaxis], 3, axis=-1).astype(np.float32)
        tables = self._color_tables(source, visible_only, isolated, anatomy_only)
        # aparc+aseg supplies the most detailed FreeSurfer overlay. For a 2D
        # blend use a single atlas to avoid applying its shared labels twice.
        if source == "freesurfer" and len(tables) > 1:
            tables = tables[:1]
        for key, color_table in tables:
            if not color_table:
                continue
            labels = np.take(self.maps[key], [index], axis=array_axis)
            entries = np.array(sorted(color_table))
            lookup = np.array([color_table[value] for value in entries], dtype=np.float32)
            positions = np.searchsorted(entries, labels).clip(max=len(entries) - 1)
            match = entries[positions] == labels
            colors = lookup[positions]
            if anatomy_only:
                rgba[match] = colors[match]
            else:
                alpha = colors[..., 3:] * match[..., np.newaxis] * opacity
                rgb = rgb * (1 - alpha) + colors[..., :3] * alpha
        output = rgba if anatomy_only else rgb
        return np.ascontiguousarray(np.rint(output * 255), dtype=np.uint8)

    def label_at(self, index, source=None):
        """Find the most specific known structure at an LPS grid index."""
        reversed_index = tuple(reversed(index))
        by_id = {s.label_value: s for s in self.structures if s.mask_key in MAPS}
        if source != TISSUE_MAP_KEY:
            for key in ("fs_aparc_aseg", "fs_aseg"):
                if key in self.maps:
                    label = int(self.maps[key][reversed_index])
                    if label in by_id:
                        return by_id[label]
        if source != "freesurfer" and TISSUE_MAP_KEY in self.maps:
            value = int(self.maps[TISSUE_MAP_KEY][reversed_index])
            for structure in reversed(self.structures):
                if structure.mask_key == TISSUE_MAP_KEY and structure.label_value == value:
                    return structure
                if structure.key != "brain" and value in CHARM_LABELS.get(structure.key, ()):
                    return structure
        if _LEGACY in self.maps:
            value = int(self.maps[_LEGACY][reversed_index])
            return next((s for s in self.structures if self._legacy_ids.get(s.key) == value), None)
        return None
