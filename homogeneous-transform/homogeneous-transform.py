import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.asarray(T, dtype=float)
    points = np.asarray(points, dtype=float)

    # Check whether input is a single point
    single_point = points.ndim == 1
    points = np.atleast_2d(points)

    # Convert to homogeneous coordinates
    ones = np.ones((points.shape[0], 1))
    points_h = np.concatenate([points, ones], axis=1)

    # Apply transformation
    transformed = points_h @ T.T

    # Convert back to 3D coordinates
    result = transformed[:, :3] / transformed[:, 3:4]

    # Restore original shape
    return result[0] if single_point else result