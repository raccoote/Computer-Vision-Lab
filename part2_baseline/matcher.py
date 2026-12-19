import numpy as np
from scipy.spatial.distance import cdist


def mutual_matches(desc_a, desc_b):
    "Mutual nearest neighbours, with their distance and their ratio."
    distances = cdist(desc_a, desc_b)
    nearest_b = distances.argmin(axis=1)
    nearest_a = distances.argmin(axis=0)

    # keep a only if the nearest neighbour of its nearest neighbour is a again
    index_a = np.flatnonzero(nearest_a[nearest_b] == np.arange(len(desc_a)))
    index_b = nearest_b[index_a]
    best = distances[index_a, index_b]

    # second best distance, in both directions
    second_a = np.partition(distances[index_a], 1, axis=1)[:, 1]
    second_b = np.partition(distances[:, index_b], 1, axis=0)[1]
    second = np.minimum(second_a, second_b)

    ratio = np.ones(len(best))   # stays 1 if both distances are 0
    ok = second > 0
    ratio[ok] = best[ok] / second[ok]
    return index_a, index_b, best, ratio


def match(desc_a, desc_b, ratio_threshold=0.75):
    "List of (index_a, index_b, distance) that pass the mutual and the ratio test."
    matches = []
    for a, b, distance, ratio in zip(*mutual_matches(desc_a, desc_b)):
        if ratio < ratio_threshold:
            matches.append((int(a), int(b), float(distance)))
    return matches
