"""Geometric transformations and coordinate frame helpers.

All internal computations are performed in millimetres (mm).

Frame conventions used across NeuroMap 3D
------------------------------------------
``scanner RAS``
    Patient-based right-anterior-superior frame anchored at the scanner
    isocenter.  ``+x`` points to the patient's right, ``+y`` to the front,
    ``+z`` upwards.  Volume data is converted from the LPS convention used by
    DICOM/SimpleITK into this frame at load time.

``head RAS``
    Anatomical frame anchored at the inter-auricular point (midpoint between
    the left and right preauricular landmarks).  Axis directions are derived
    from the patient specific landmarks, so the axes are *not* necessarily
    parallel to the scanner axes.

``template RAS``
    The frame of the reference 10-20 template (Colin27 derived, distributed
    with MNE).  Used as the intermediate space when transferring standard
    electrode positions onto an individual head.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "as_points",
    "apply_affine",
    "invert_affine",
    "lps_to_ras",
    "ras_to_lps",
    "rigid_fit",
    "unit",
]


def as_points(value) -> np.ndarray:
    """Return ``value`` as a ``(N, 3)`` float array."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected points with shape (N, 3), got {arr.shape}")
    return arr


def unit(vector: np.ndarray) -> np.ndarray:
    """Normalise ``vector``; raise for zero-length input."""
    vec = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError("cannot normalise a zero-length vector")
    return vec / norm


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    """Invert a 4x4 affine matrix."""
    mat = np.asarray(matrix, dtype=float)
    if mat.shape != (4, 4):
        raise ValueError("affine matrix must be 4x4")
    try:
        return np.linalg.inv(mat)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - defensive
        raise ValueError(f"affine matrix is singular: {exc}") from exc


def apply_affine(matrix: np.ndarray, points) -> np.ndarray:
    """Apply a 4x4 affine matrix to ``points`` (``(N, 3)``)."""
    mat = np.asarray(matrix, dtype=float)
    pts = as_points(points)
    homogeneous = np.hstack([pts, np.ones((pts.shape[0], 1))])
    return (homogeneous @ mat.T)[:, :3]


def lps_to_ras(matrix: np.ndarray) -> np.ndarray:
    """Convert a 4x4 affine matrix from LPS to RAS.

    DICOM/SimpleITK store patient coordinates in LPS (``+x`` left,
    ``+y`` posterior, ``+z`` superior).  NeuroMap 3D works in RAS.
    """
    mat = np.asarray(matrix, dtype=float).copy()
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ mat @ flip


def ras_to_lps(matrix: np.ndarray) -> np.ndarray:
    """Convert a 4x4 affine matrix from RAS to LPS (inverse of the above)."""
    return lps_to_ras(matrix)


def rigid_fit(
    source: np.ndarray,
    target: np.ndarray,
    with_scale: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Least-squares fit of a similarity transform.

    Parameters
    ----------
    source, target:
        ``(N, 3)`` arrays of corresponding points.
    with_scale:
        When ``True`` a uniform (isotropic) scale is estimated as well.

    Returns
    -------
    matrix:
        4x4 affine matrix mapping ``source`` onto ``target``.
    rms:
        Root-mean-square residual of the fit, in the units of ``target``.
    scale:
        The estimated uniform scale factor.
    """
    src = as_points(source)
    dst = as_points(target)
    if src.shape != dst.shape:
        raise ValueError("source and target must have the same shape")
    if src.shape[0] < 3:
        raise ValueError("at least three correspondences are required")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    covariance = dst_c.T @ src_c
    u, _s, vt = np.linalg.svd(covariance)
    d = np.sign(np.linalg.det(u @ vt))
    correction = np.diag([1.0, 1.0, d])
    rotation = u @ correction @ vt

    if with_scale:
        denom = float((src_c**2).sum())
        scale = float((src_c * (dst_c @ rotation)).sum() / denom) if denom > 0 else 1.0
        if scale <= 0:
            scale = 1.0
    else:
        scale = 1.0

    translation = dst_mean - scale * (rotation @ src_mean)

    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation

    residual = apply_affine(matrix, src) - dst
    rms = float(np.sqrt((residual**2).sum(axis=1).mean()))
    return matrix, rms, scale


def anisotropic_similarity_fit(
    source: np.ndarray,
    target: np.ndarray,
    anisotropic: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit a rotation with a scale to point correspondences.

    With ``anisotropic=False`` a single isotropic scale is estimated, which
    is the more stable variant; with ``anisotropic=True`` the three axes may
    be scaled independently.

    Four correspondences (for example nasion, inion and the two preauricular
    points) are enough to determine the transformation and to keep the
    residual small.

    Returns
    -------
    matrix:
        4x4 affine matrix.
    rms:
        Root-mean-square residual of the fit (mm).
    scales:
        The estimated scale factors.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    src = as_points(source)
    dst = as_points(target)
    if src.shape != dst.shape:
        raise ValueError("source and target must have the same shape")
    if src.shape[0] < 3:
        raise ValueError("at least three correspondences are required")

    # Initial guess: isotropic similarity.
    initial, _, scale0 = rigid_fit(src, dst, with_scale=True)
    rotvec = Rotation.from_matrix(initial[:3, :3] / scale0).as_rotvec()
    translation = initial[:3, 3]

    if anisotropic:
        x0 = np.concatenate([rotvec, np.log([scale0] * 3), translation])

        def _residual(parameters: np.ndarray) -> np.ndarray:
            rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
            scales = np.exp(parameters[3:6])
            offset = parameters[6:9]
            predicted = (rotation @ (src * scales).T).T + offset
            return (predicted - dst).ravel()

        solution = least_squares(_residual, x0, method="lm", max_nfev=2000)
        rotation = Rotation.from_rotvec(solution.x[:3]).as_matrix()
        scales = np.exp(solution.x[3:6])
        offset = solution.x[6:9]
    else:
        x0 = np.concatenate([rotvec, [np.log(scale0)], translation])

        def _residual(parameters: np.ndarray) -> np.ndarray:
            rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
            scale = float(np.exp(parameters[3]))
            offset = parameters[4:7]
            predicted = (rotation @ (src * scale).T).T + offset
            return (predicted - dst).ravel()

        solution = least_squares(_residual, x0, method="lm", max_nfev=2000)
        rotation = Rotation.from_rotvec(solution.x[:3]).as_matrix()
        scale = float(np.exp(solution.x[3]))
        scales = np.array([scale, scale, scale])
        offset = solution.x[4:7]

    matrix = np.eye(4)
    matrix[:3, :3] = rotation @ np.diag(scales)
    matrix[:3, 3] = offset

    residual = solution.fun
    rms = float(np.sqrt((residual**2).mean()))
    return matrix, rms, scales


@dataclass(frozen=True)
class Frame:
    """An orthonormal frame with a millimetre origin.

    The axes are stored as the columns of a 3x3 matrix: ``axes[:, 0]`` is the
    direction of the local ``+x`` axis and so on.
    """

    origin: np.ndarray
    axes: np.ndarray

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=float).reshape(3)
        axes = np.asarray(self.axes, dtype=float)
        if axes.shape != (3, 3):
            raise ValueError("axes must be a 3x3 matrix")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "axes", axes)

    @property
    def x_axis(self) -> np.ndarray:
        return self.axes[:, 0]

    @property
    def y_axis(self) -> np.ndarray:
        return self.axes[:, 1]

    @property
    def z_axis(self) -> np.ndarray:
        return self.axes[:, 2]

    def to_matrix(self) -> np.ndarray:
        """4x4 affine matrix mapping local coordinates to the parent frame."""
        matrix = np.eye(4)
        matrix[:3, :3] = self.axes
        matrix[:3, 3] = self.origin
        return matrix

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Frame":
        mat = np.asarray(matrix, dtype=float)
        return cls(origin=mat[:3, 3].copy(), axes=mat[:3, :3].copy())

    def to_local(self, points) -> np.ndarray:
        """Express ``points`` (parent frame) in this local frame.

        A single point (shape ``(3,)``) keeps its shape.
        """
        single = np.asarray(points).ndim == 1
        mat = invert_affine(self.to_matrix())
        result = apply_affine(mat, points)
        return result[0] if single else result

    def to_parent(self, points) -> np.ndarray:
        """Express ``points`` given in this local frame in the parent frame.

        A single point (shape ``(3,)``) keeps its shape.
        """
        single = np.asarray(points).ndim == 1
        result = apply_affine(self.to_matrix(), points)
        return result[0] if single else result
