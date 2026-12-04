def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    # Write code here
    rows = len(X)
    cols = len(X[0])

    output = []

    for i in range(rows // pool_size):
        row = []

        for j in range(cols // pool_size):
            total = 0

            for r in range(pool_size):
                for c in range(pool_size):
                    total += X[i * pool_size + r][j * pool_size + c]

            average = total / (pool_size * pool_size)
            row.append(average)

        output.append(row)

    return output