import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.array(T, dtype=float)
    points = np.array(points, dtype=float)

    if points.ndim == 1:
        homogeneous = np.append(points, 1)
        transformed = T @ homogeneous

        return transformed[:3] / transformed[3]

    else:
        ones = np.ones((points.shape[0], 1))

        homogeneous = np.hstack((points, ones))

        transformed = homogeneous @ T.T

        return transformed[:, :3] / transformed[:, 3:4]