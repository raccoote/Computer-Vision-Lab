import numpy as np
from scipy.spatial.distance import cdist


def mutual_matches(descriptors_a, descriptors_b):
    """Mutual nearest neighbours with their distance and their ratio.

    The ratio is nearest / second-nearest distance, taken in both directions;
    the worse (larger) of the two is kept. Returns four equal-length arrays:
    index_a, index_b, distance, ratio.
    """
    descriptors_a = np.asarray(descriptors_a, dtype=np.float32)
    descriptors_b = np.asarray(descriptors_b, dtype=np.float32)
    if descriptors_a.ndim != 2 or descriptors_b.ndim != 2:
        raise ValueError("descriptors must be two-dimensional arrays")
    if descriptors_a.shape[1] != descriptors_b.shape[1]:
        raise ValueError("descriptor dimensions must match")
    if len(descriptors_a) < 2 or len(descriptors_b) < 2:
        empty = np.empty(0)
        return empty.astype(int), empty.astype(int), empty, empty

    distances = cdist(descriptors_a, descriptors_b, metric="euclidean")
    nearest_b = np.argmin(distances, axis=1)
    nearest_a = np.argmin(distances, axis=0)
    index_a = np.flatnonzero(nearest_a[nearest_b] == np.arange(len(distances)))
    index_b = nearest_b[index_a]

    best = distances[index_a, index_b]
    second_for_a = np.partition(distances[index_a], 1, axis=1)[:, 1]
    second_for_b = np.partition(distances[:, index_b], 1, axis=0)[1]
    second = np.minimum(second_for_a, second_for_b)
    # Two equally close neighbours are fully ambiguous: ratio 1.
    ratio = np.divide(best, second, out=np.ones_like(best), where=second > 0)
    return index_a, index_b, best, ratio


def match(descriptors_a, descriptors_b, ratio_threshold=0.75):
    """Return (index_a, index_b, distance) matches using mutual NN and ratio tests."""
    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must be between 0 and 1")
    index_a, index_b, distance, ratio = mutual_matches(descriptors_a, descriptors_b)
    return [(int(a), int(b), float(d))
            for a, b, d, r in zip(index_a, index_b, distance, ratio) if r < ratio_threshold]
