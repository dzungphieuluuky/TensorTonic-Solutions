import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    a = np.asarray(a)
    b = np.asarray(b)
    y = np.asarray(y)
    dist = np.sqrt(np.sum((a - b)**2, axis=-1))
    l = y*dist**2 + (1 - y) * np.maximum(0, margin - dist)**2
    res = 0
    if reduction == 'mean':
        res = np.mean(l)
    else:
        res = np.sum(l)
    return float(res)