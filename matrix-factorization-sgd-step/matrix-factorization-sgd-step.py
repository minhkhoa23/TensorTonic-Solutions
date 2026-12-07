import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    # Write code here
    # Step 1: Convert to NumPy arrays
    U = np.asarray(U, dtype=float)
    V = np.asarray(V, dtype=float)

    # Step 2: Predict rating
    pred = np.dot(U, V)

    # Step 3: Calculate prediction error
    error = r - pred

    # Step 4: Update user vector
    new_U = U + lr * (error * V - reg * U)

    # Step 5: Update item vector
    new_V = V + lr * (error * U - reg * V)

    # Step 6: Return updated vectors
    return [new_U.tolist(), new_V.tolist()]