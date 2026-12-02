import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    # Step 1: Convert to NumPy array
    A = np.asarray(matrix, dtype=float)

    # Step 2: Calculate eigenvalues
    eigenvalues = np.linalg.eigvals(A)

    # Step 3: Extract real values
    eigenvalues = eigenvalues.real

    # Step 4: Sort in ascending order
    return np.sort(eigenvalues)