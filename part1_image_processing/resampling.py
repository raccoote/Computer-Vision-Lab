from part1_image_processing.gaussian import gaussian_filter, gaussian_kernel
import numpy as np


def upsample_nearest(image):
    image = np.asarray(image)
    expanded_shape = (image.shape[0] * 2, image.shape[1] * 2) + image.shape[2:]
    expanded = np.zeros(expanded_shape, dtype=np.float64)
    expanded[::2, ::2, ...] = image
    nearest_kernel = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ])
    reconstructed = gaussian_filter(expanded, nearest_kernel, boundary="fill")
    reconstructed[-1, :, ...] = reconstructed[-2, :, ...]
    reconstructed[:, -1, ...] = reconstructed[:, -2, ...]
    if np.issubdtype(image.dtype, np.integer):
        reconstructed = np.rint(reconstructed)
    return np.clip(reconstructed, 0, 255).astype(image.dtype)


def upsample_bilinear(image):
    image = np.asarray(image)
    expanded_shape = (image.shape[0] * 2, image.shape[1] * 2) + image.shape[2:]
    expanded = np.zeros(expanded_shape, dtype=np.float64)
    expanded[::2, ::2, ...] = image
    interpolation_axis = np.array([0.5, 1.0, 0.5])
    bilinear_kernel = np.outer(interpolation_axis, interpolation_axis)
    reconstructed = gaussian_filter(expanded, bilinear_kernel, boundary="fill")
    reconstructed[-1, :, ...] = reconstructed[-2, :, ...]
    reconstructed[:, -1, ...] = reconstructed[:, -2, ...]
    if np.issubdtype(image.dtype, np.integer):
        reconstructed = np.rint(reconstructed)
    return np.clip(reconstructed, 0, 255).astype(image.dtype)


def downsample(image, sigma=1.0):
    if sigma <= 0:
        raise ValueError("sigma must be positive; use downsample_without_filter for naive sampling")
    kernel_size = 2 * int(np.ceil(3 * sigma)) + 1
    kernel = gaussian_kernel(kernel_size, sigma)
    blurred = gaussian_filter(image, kernel)
    if np.issubdtype(np.asarray(image).dtype, np.integer):
        blurred = np.rint(blurred)
    return np.clip(blurred, 0, 255).astype(np.asarray(image).dtype)[::2, ::2, ...]

def downsample_without_filter(image):
    return np.asarray(image)[::2, ::2, ...]