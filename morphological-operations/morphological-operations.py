def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    # Write code here
    if not image or not image[0]:
        return image

    # Step 1: Get image and kernel dimensions
    H = len(image)
    W = len(image[0])

    kH = len(kernel)
    kW = len(kernel[0])

    # Step 2: Calculate padding
    pad_h = kH // 2
    pad_w = kW // 2

    # Step 3: Create zero-padded image
    padded = [
        [0] * (W + 2 * pad_w)
        for _ in range(H + 2 * pad_h)
    ]

    # Copy original image into padded image
    for i in range(H):
        for j in range(W):
            padded[i + pad_h][j + pad_w] = image[i][j]

    # Step 4: Get active kernel positions
    active = [
        (ki, kj)
        for ki in range(kH)
        for kj in range(kW)
        if kernel[ki][kj] == 1
    ]

    # Step 5: Initialize output
    output = [[0] * W for _ in range(H)]

    # Step 6: Apply morphological operation
    for i in range(H):
        for j in range(W):

            if operation == "erode":
                output[i][j] = int(all(
                    padded[i + ki][j + kj] == 1
                    for ki, kj in active
                ))

            elif operation == "dilate":
                output[i][j] = int(any(
                    padded[i + ki][j + kj] == 1
                    for ki, kj in active
                ))

            else:
                raise ValueError("Invalid operation")

    return output