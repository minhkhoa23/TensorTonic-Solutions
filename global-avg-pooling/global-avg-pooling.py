import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    # Write code here
    # Step 1: Convert input to NumPy array
    x = np.asarray(x, dtype=float)

    # Step 2: Global average pooling
    if x.ndim == 3:
        # Shape: (C, H, W)
        return np.mean(x, axis=(1, 2))

    elif x.ndim == 4:
        # Shape: (N, C, H, W)
        return np.mean(x, axis=(2, 3))
