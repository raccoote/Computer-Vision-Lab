import numpy as np


def _get_cv2():
    try:
        import cv2
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "OpenCV is required for SIFT. Install project dependencies with "
            "'python -m pip install -r requirements.txt' in the same Python "
            "environment used to run this command."
        ) from error
    return cv2


def detect(image, max_features=2000):
    """Return SIFT keypoint coordinates and descriptors for an RGB or gray image."""
    if max_features < 1:
        raise ValueError("max_features must be a positive integer")
    cv2 = _get_cv2()
    image = np.asarray(image)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("image must be a grayscale or RGB array")

    if gray.dtype != np.uint8:
        gray = np.asarray(gray, dtype=np.float32)
        if gray.size and gray.max() <= 1:
            gray = gray * 255
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32)

    selected_indices = sorted(
        range(len(keypoints)),
        key=lambda index: (-keypoints[index].response, index),
    )[:max_features]
    points = np.asarray(
        [keypoints[index].pt for index in selected_indices], dtype=np.float32
    )
    descriptors = descriptors[selected_indices].astype(np.float32, copy=False)
    return points, descriptors
