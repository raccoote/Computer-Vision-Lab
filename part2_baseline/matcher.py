import numpy as np


def match(descriptors_a, descriptors_b, ratio_threshold=0.75):
    """Return (index_a, index_b, distance) matches using mutual NN and ratio tests."""
    descriptors_a = np.asarray(descriptors_a, dtype=np.float32)
    descriptors_b = np.asarray(descriptors_b, dtype=np.float32)
    if descriptors_a.ndim != 2 or descriptors_b.ndim != 2:
        raise ValueError("descriptors must be two-dimensional arrays")
    if descriptors_a.shape[1:] != descriptors_b.shape[1:]:
        raise ValueError("descriptor dimensions must match")
    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must be between 0 and 1")
    if len(descriptors_a) == 0 or len(descriptors_b) < 2 or len(descriptors_a) < 2:
        return []

    squared_distances = (
        np.sum(descriptors_a ** 2, axis=1)[:, None]
        + np.sum(descriptors_b ** 2, axis=1)[None, :]
        - 2 * descriptors_a @ descriptors_b.T
    )
    np.maximum(squared_distances, 0, out=squared_distances)

    nearest_b = np.argmin(squared_distances, axis=1)
    nearest_a = np.argmin(squared_distances, axis=0)
    ratio_squared = ratio_threshold ** 2

    best_two_b = np.partition(squared_distances, 1, axis=1)[:, :2]
    best_two_a = np.partition(squared_distances, 1, axis=0)[:2, :]
    passes_a = best_two_b[:, 0] < ratio_squared * best_two_b[:, 1]
    passes_b = best_two_a[0, :] < ratio_squared * best_two_a[1, :]

    matches = []
    for index_a, index_b in enumerate(nearest_b):
        if nearest_a[index_b] == index_a and passes_a[index_a] and passes_b[index_b]:
            distance = float(np.sqrt(squared_distances[index_a, index_b]))
            matches.append((index_a, int(index_b), distance))
    return matches
