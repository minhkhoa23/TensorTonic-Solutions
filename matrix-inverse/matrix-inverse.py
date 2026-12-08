import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # Write code here
    # Step 1: Convert to NumPy array
    A = np.asarray(A, dtype=float)

    # Step 2: Check if matrix is square
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None

    # Step 3: Compute inverse
    try:
        inverse = np.linalg.inv(A)
        return inverse

    except np.linalg.LinAlgError:
        return None