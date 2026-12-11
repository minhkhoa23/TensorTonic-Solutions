def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    anchors = []

    # Step 1: Compute stride
    stride = image_size / feature_size

    # Step 2: Iterate over feature map
    for i in range(feature_size):
        for j in range(feature_size):

            # Compute center coordinates
            cx = (j + 0.5) * stride
            cy = (i + 0.5) * stride

            # Step 3: Iterate over scales
            for s in scales:

                # Step 4: Iterate over aspect ratios
                for r in aspect_ratios:

                    w = s * math.sqrt(r)
                    h = s / math.sqrt(r)

                    # Step 5: Compute box coordinates
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2

                    anchors.append([x1, y1, x2, y2])

    return anchors