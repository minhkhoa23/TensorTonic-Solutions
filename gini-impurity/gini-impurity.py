import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    # Write code here
    def gini(y):
        if len(y) == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)

        probabilities = counts / len(y)

        return 1.0 - np.sum(probabilities ** 2)

    # Step 1: Calculate node sizes
    n_left = len(y_left)
    n_right = len(y_right)
    total = n_left + n_right

    if total == 0:
        return 0.0

    # Step 2: Calculate Gini of each node
    gini_left = gini(y_left)
    gini_right = gini(y_right)

    # Step 3: Calculate weighted Gini
    impurity = (
        (n_left / total) * gini_left
        + (n_right / total) * gini_right
    )

    return float(impurity)
