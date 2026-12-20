import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here
    # Step 1: Convert to NumPy arrays
    x = np.asarray(x, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    # Step 2: Get dimensions
    N, C_in, H, width = x.shape
    C_out, _, kH, kW = W.shape

    # Step 3: Calculate output dimensions
    outH = H - kH + 1
    outW = width - kW + 1

    # Step 4: Initialize output
    output = np.zeros(
        (N, C_out, outH, outW),
        dtype=float
    )

    # Step 5: Perform convolution
    for n in range(N):
        for f in range(C_out):
            for i in range(outH):
                for j in range(outW):

                    patch = x[
                        n, :,
                        i:i+kH,
                        j:j+kW
                    ]

                    output[n, f, i, j] = (
                        np.sum(patch * W[f]) + b[f]
                    )

    return output