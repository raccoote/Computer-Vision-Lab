import cv2
import numpy as np
from scipy.spatial.distance import cdist


def learn_vocabulary(descriptors, size, max_samples=90_000, iterations=20, seed=0):
    "k-means on the descriptors. The cluster centres are the visual words."
    if len(descriptors) > max_samples:
        rng = np.random.default_rng(seed)
        descriptors = descriptors[rng.choice(len(descriptors), max_samples, replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, iterations, 0.1)
    _, _, centres = cv2.kmeans(descriptors.astype(np.float32), size, None,
                               criteria, 1, cv2.KMEANS_PP_CENTERS)
    return centres


def assign_words(descriptors, words):
    "Index of the nearest word for every descriptor."
    nearest = []
    for i in range(0, len(descriptors), 2048):   # in blocks, to save memory
        distances = cdist(descriptors[i:i + 2048], words, metric="sqeuclidean")
        nearest.append(distances.argmin(axis=1))
    return np.concatenate(nearest)


def word_frequencies(descriptors, words):
    counts = np.bincount(assign_words(descriptors, words), minlength=len(words))
    return counts / len(descriptors)


def inverse_document_frequency(frequencies):
    "Rare words get a high weight, common words a low one."
    n_images = len(frequencies)
    images_with_word = np.count_nonzero(frequencies, axis=0)
    return np.log((n_images + 1) / (images_with_word + 1)) + 1


def normalise(vectors):
    "Unit length, so the dot product is the cosine similarity."
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
