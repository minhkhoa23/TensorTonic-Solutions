from collections import Counter

def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    # Write code here
    def gini(labels):
        counts = Counter(labels)
        n = len(labels)
        return 1 - sum((c / n) ** 2
                       for c in counts.values())

    n_samples = len(X)
    n_features = len(X[0])

    best_gini = float('inf')
    best_feature = None
    best_threshold = None

    for feature in range(n_features):

        values = sorted(set(row[feature] for row in X))

        for i in range(len(values) - 1):

            threshold = (values[i] + values[i + 1]) / 2

            left = []
            right = []

            for j in range(n_samples):
                if X[j][feature] <= threshold:
                    left.append(y[j])
                else:
                    right.append(y[j])

            if not left or not right:
                continue

            score = (
                len(left) / n_samples * gini(left)
                + len(right) / n_samples * gini(right)
            )

            if score < best_gini:
                best_gini = score
                best_feature = feature
                best_threshold = threshold

    return [best_feature, best_threshold]