import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Write code here
    eps = 1e-9

    # Step 1: Group training samples by class
    groups = {}

    for x, y in zip(X_train, y_train):
        groups.setdefault(y, []).append(x)

    # Step 2: Calculate class statistics
    stats = {}

    for c in sorted(groups):
        rows = groups[c]
        n = len(rows)

        prior = n / len(X_train)

        means = []
        variances = []

        for col in zip(*rows):

            mean = sum(col) / n

            var = sum(
                (v - mean)**2 for v in col
            ) / n + eps

            means.append(mean)
            variances.append(var)

        stats[c] = (
            math.log(prior),
            means,
            variances
        )

    # Step 3: Predict test samples
    predictions = []

    for x in X_test:
        scores = {}

        for c, (log_prior, means, variances) in stats.items():

            score = log_prior

            for value, mean, var in zip(x, means, variances):

                score += (
                    -0.5 * math.log(2 * math.pi * var)
                    - (value - mean)**2 / (2 * var)
                )

            scores[c] = score

        # Step 4: Select class with maximum score
        best_class = max(scores, key=scores.get)

        predictions.append(best_class)

    return predictions