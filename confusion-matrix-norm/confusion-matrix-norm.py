import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    # Write code here
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    if num_classes is None:
        num_classes = max(y_true.max(), y_pred.max()) + 1

    cm = np.zeros((num_classes, num_classes), dtype=int)

    np.add.at(cm, (y_true, y_pred), 1)

    if normalize == "none":
        return cm

    if normalize == "true":
        denominator = cm.sum(axis=1, keepdims=True)

    elif normalize == "pred":
        denominator = cm.sum(axis=0, keepdims=True)

    elif normalize == "all":
        denominator = cm.sum()

    else:
        raise ValueError("Invalid normalization mode")

    return np.divide(
        cm,
        denominator,
        out=np.zeros_like(cm, dtype=float),
        where=denominator != 0
    )