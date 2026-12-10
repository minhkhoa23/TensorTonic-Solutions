import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    # Step 1: Convert to NumPy arrays
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # Step 2: Calculate dot product
    dot_product = np.dot(a, b)

    # Step 3: Calculate vector norms
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    # Step 4: Handle zero vectors
    if norm_a == 0 or norm_b == 0:
        return 0.0

    # Step 5: Calculate cosine similarity
    similarity = dot_product / (norm_a * norm_b)

    return float(similarity)
