def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float.
    """
    # Write code here
    if step == total_steps:
        return final_lr
    if step < warmup_steps:
        return step * initial_lr / warmup_steps
    elif step > total_steps:
        return final_lr
    else:
        return final_lr + (initial_lr - final_lr) * (total_steps - step) / (total_steps - warmup_steps)
