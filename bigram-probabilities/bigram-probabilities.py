import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    """
    Returns a dictionary with vocab, counts, and probabilities.
    """
    # Write code here
    # Step 1: Create sorted vocabulary
    vocab = sorted(set(tokens))

    # Step 2: Create token-to-index mapping
    token_to_idx = {
        token: i for i, token in enumerate(vocab)
    }

    V = len(vocab)

    # Step 3: Initialize count matrix
    counts = np.zeros((V, V), dtype=int)

    # Step 4: Count adjacent token pairs
    for i in range(len(tokens) - 1):
        a = token_to_idx[tokens[i]]
        b = token_to_idx[tokens[i + 1]]

        counts[a, b] += 1

    # Step 5: Calculate row sums
    row_sums = counts.sum(axis=1, keepdims=True)

    # Step 6: Apply Add-1 (Laplace) smoothing
    if V == 0:
        probabilities = np.zeros((0, 0), dtype=float)
    else:
        probabilities = (counts + 1) / (row_sums + V)
        probabilities = np.round(probabilities, 6)

    # Step 7: Return results
    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }
