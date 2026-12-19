import numpy as np
from scipy.signal import convolve2d


def gaussian_kernel(size, sigma):
    radius = size // 2
    x = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()   # sum = 1, so the brightness stays the same


def gaussian_filter(image, kernel, boundary="symm"):
    image = image.astype(float)
    if image.ndim == 2:
        return convolve2d(image, kernel, mode="same", boundary=boundary)
    # color image: filter each channel on its own
    result = np.zeros_like(image)
    for c in range(image.shape[2]):
        result[:, :, c] = convolve2d(image[:, :, c], kernel, mode="same", boundary=boundary)
    return result
