import numpy as np

from part1_image_processing.gaussian import gaussian_filter, gaussian_kernel


def to_image(result, dtype):
    "Go back to the type of the input image (usually uint8)."
    if np.issubdtype(dtype, np.integer):
        result = np.rint(result)
    return np.clip(result, 0, 255).astype(dtype)


def zero_insert(image):
    "Double the size and leave zeros between the pixels."
    h, w = image.shape[:2]
    up = np.zeros((2 * h, 2 * w) + image.shape[2:])
    up[::2, ::2] = image
    return up


def upsample(image, kernel):
    up = gaussian_filter(zero_insert(image), kernel, boundary="fill")
    # the last row and column have no neighbour, so copy the previous one
    up[-1] = up[-2]
    up[:, -1] = up[:, -2]
    return to_image(up, image.dtype)


def upsample_nearest(image):
    kernel = np.array([[0, 0, 0],
                       [0, 1, 1],
                       [0, 1, 1]])
    return upsample(image, kernel)


def upsample_bilinear(image):
    kernel = np.array([[0.25, 0.5, 0.25],
                       [0.5,  1.0, 0.5],
                       [0.25, 0.5, 0.25]])
    return upsample(image, kernel)


def downsample(image, sigma=1.0):
    "Blur first, then keep every second pixel."
    size = 2 * int(np.ceil(3 * sigma)) + 1
    blurred = gaussian_filter(image, gaussian_kernel(size, sigma))
    return to_image(blurred, image.dtype)[::2, ::2]


def downsample_without_filter(image):
    return image[::2, ::2]
