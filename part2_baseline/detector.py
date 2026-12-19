import cv2
import numpy as np


def ranked_keypoints(gray, max_features):
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints = sift.detect(gray, None)
    # strongest first. SIFT can return a few more than we asked for
    return sorted(keypoints, key=lambda k: -k.response)[:max_features]


def detect(gray, max_features=500):
    "Positions (x, y) and descriptors of the SIFT keypoints."
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.compute(gray, ranked_keypoints(gray, max_features))
    points = np.array([k.pt for k in keypoints], np.float32)
    return points, descriptors
