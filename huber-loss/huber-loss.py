import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    error = y_true - y_pred
    total_erorr = np.where(np.abs(error) <= delta, error**2 / 2, delta*(np.abs(error) - delta/2))
    return np.mean(total_erorr)