"""Rigid transformations for three-dimensional points."""

import numpy as np

from spherical_camera_sensor_fusion.models import FloatArray


def transform_points(points: FloatArray, transform: FloatArray) -> FloatArray:
    """Apply a 4x4 rigid transform to an array of XYZ points."""
    xyz = _validate_points(points)
    matrix = validate_transform(transform)
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def make_transform(rotation: FloatArray, translation: FloatArray) -> FloatArray:
    """Build a homogeneous transform from rotation and translation values."""
    rotation_matrix = np.asarray(rotation, dtype=np.float64)
    translation_vector = np.asarray(translation, dtype=np.float64)
    if rotation_matrix.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    if translation_vector.shape != (3,):
        raise ValueError("translation must have shape (3,)")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = translation_vector
    return validate_transform(transform)


def perturb_transform(
    transform: FloatArray,
    yaw_degrees: float = 5.0,
    translation_x_m: float = 0.1,
) -> FloatArray:
    """Add a camera-frame yaw and x translation for calibration ablation."""
    matrix = validate_transform(transform).copy()
    radians = np.deg2rad(yaw_degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    yaw = np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )
    matrix[:3, :3] = yaw @ matrix[:3, :3]
    matrix[0, 3] += translation_x_m
    return matrix


def validate_transform(transform: FloatArray) -> FloatArray:
    """Return a valid homogeneous rigid transform as float64."""
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("transform must contain finite values")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("transform must have a homogeneous final row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
        raise ValueError("rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError("rotation determinant must be one")
    return matrix


def _validate_points(points: FloatArray) -> FloatArray:
    """Return points with a validated shape and numeric type."""
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return xyz
