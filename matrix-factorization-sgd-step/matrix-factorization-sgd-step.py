import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    # Write code here
    U = np.asarray(U)
    V = np.asarray(V)
    error = r - np.dot(U, V)
    new_U = U + lr * (error * V - reg * U)
    new_V = V + lr * (error * U - reg * V)
    return new_U, new_V