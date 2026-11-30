def simple_moving_average(values: list, window_size: int) -> list:
    """
    Returns the mean of every complete sliding window.
    """
    # Write code here
    n = len(values)
    res = [0] * (n - window_size + 1)
    for i in range(n - window_size + 1):
        temp = 0
        for j in range(i, i + window_size):
            temp += values[j]
        temp /= window_size
        res[i] = temp
    return res
