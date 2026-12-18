import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    X = np.asarray(X)
    y = np.asarray(y)
    N, D = X.shape
    pre_inverse = (X.T @ X + lam * np.eye(D))
    result = np.linalg.inv(pre_inverse) @ X.T @ y
    return result
