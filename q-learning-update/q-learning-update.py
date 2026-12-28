import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    # Write code here
    # Step 1: Convert to NumPy array
    Q = np.array(Q, dtype=float)

    # Step 2: Get current Q-value
    current_q = Q[s, a]

    # Step 3: Find maximum Q-value of next state
    max_next_q = np.max(Q[s_next])

    # Step 4: Calculate TD target
    td_target = r + gamma * max_next_q

    # Step 5: Calculate TD error
    td_error = td_target - current_q

    # Step 6: Update Q-value
    Q[s, a] = current_q + alpha * td_error

    return Q