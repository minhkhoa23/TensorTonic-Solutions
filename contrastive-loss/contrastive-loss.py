import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    # Step 1: Convert inputs to NumPy arrays
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    # Step 2: Compute Euclidean distances
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")

    if a.ndim == 1:
        if len(y) == 1:
            distances = np.array([np.linalg.norm(a - b)])
        else:
            distances = np.abs(a - b)
    elif a.ndim == 2:
        distances = np.linalg.norm(a - b, axis=1)
    else:
        raise ValueError("a and b must be 1D or 2D")

    if len(y) != len(distances):
        raise ValueError("y must match the number of pairs")

    # Step 3: Positive pair loss
    positive_loss = y * distances**2

    # Step 4: Negative pair loss
    negative_loss = (
        (1 - y) *
        np.maximum(0, margin - distances)**2
    )

    # Step 5: Total loss for each pair
    losses = positive_loss + negative_loss

    # Step 6: Apply reduction
    if reduction == "mean":
        return float(np.mean(losses))
    elif reduction == "sum":
        return float(np.sum(losses))
    else:
        raise ValueError("Invalid reduction")