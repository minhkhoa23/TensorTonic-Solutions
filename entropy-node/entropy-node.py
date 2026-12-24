import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    # Step 1: Handle empty input
    if len(y) == 0:
        return 0.0

    # Step 2: Count each class
    _, counts = np.unique(y, return_counts=True)

    # Step 3: Calculate probabilities
    probabilities = counts / len(y)

    # Step 4: Calculate Shannon entropy
    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)