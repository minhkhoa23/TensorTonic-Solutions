import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    # Step 1: Number of sequences
    N = len(seqs)

    # Step 2: Determine target length
    if max_len is None:
        L = max((len(seq) for seq in seqs), default=0)
    else:
        L = max_len

    if L < 0:
        raise ValueError("max_len must be non-negative")

    # Step 3: Create padded array
    result = np.full(
        (N, L),
        pad_value,
        dtype=int
    )

    # Step 4: Copy each sequence
    for i, seq in enumerate(seqs):
        length = min(len(seq), L)
        result[i, :length] = seq[:length]

    # Step 5: Return NumPy array
    return result