def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float.
    """
    # Write code here
    # Step 1: Handle steps beyond training
    if step >= total_steps:
        return float(final_lr)

    step = max(0, step)

    # Step 2: Warmup phase
    if warmup_steps > 0 and step < warmup_steps:
        return float(initial_lr * step / warmup_steps)

    # Step 3: Calculate decay progress
    progress = (
        (step - warmup_steps)
        / (total_steps - warmup_steps)
    )

    # Step 4: Linear interpolation
    lr = initial_lr + (final_lr - initial_lr) * progress

    return float(lr)