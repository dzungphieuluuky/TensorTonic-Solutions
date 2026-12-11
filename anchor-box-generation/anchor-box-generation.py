def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    import math
    stride = image_size / feature_size
    res = []
    for i in range(feature_size):
        for j in range(feature_size):
            for scale in scales:
                for ratio in aspect_ratios:
                    w = scale * math.sqrt(ratio)
                    h = scale / math.sqrt(ratio)
                    cx = (j + 0.5) * stride
                    cy = (i + 0.5) * stride
                    res.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
    return res
