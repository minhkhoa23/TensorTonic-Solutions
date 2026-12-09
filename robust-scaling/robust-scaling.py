def robust_scaling(values: list) -> list:
    """
    Returns values centered by the median and scaled by the interquartile range.
    """
    # Write code here
    if not values:
        return []

    # Helper function to compute median
    def get_median(arr):
        n = len(arr)
        mid = n // 2

        if n % 2 == 1:
            return arr[mid]

        return (arr[mid - 1] + arr[mid]) / 2

    # Step 1: Sort values
    sorted_values = sorted(values)
    n = len(sorted_values)

    # Step 2: Compute median
    median = get_median(sorted_values)

    if n == 1:
        return [0.0]

    # Step 3: Split into lower and upper halves
    mid = n // 2

    lower_half = sorted_values[:mid]

    if n % 2 == 0:
        upper_half = sorted_values[mid:]
    else:
        upper_half = sorted_values[mid + 1:]

    # Step 4: Compute quartiles
    q1 = get_median(lower_half)
    q3 = get_median(upper_half)

    # Step 5: Compute IQR
    iqr = q3 - q1

    # Step 6: Handle zero IQR
    if iqr == 0:
        return [x - median for x in values]

    # Step 7: Robust scaling
    return [(x - median) / iqr for x in values]