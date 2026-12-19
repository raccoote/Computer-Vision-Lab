import numpy as np
from scipy.signal import convolve2d


def gaussian_kernel(size, sigma):
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    kernel = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def gaussian_filter(image, kernel, boundary="symm"):
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if image.ndim not in (2, 3):
        raise ValueError("image must be grayscale or have channel-last color planes")

    center = kernel.shape[0] // 2
    use_separable = False
    if kernel.shape[0] == kernel.shape[1] and kernel[center, center] != 0:
        separable = np.outer(kernel[:, center], kernel[center, :]) / kernel[center, center]
        use_separable = np.allclose(kernel, separable, rtol=1e-12, atol=1e-14)

    def filter_plane(plane):
        if use_separable:
            center_scale = np.sqrt(kernel[center, center])
            vertical = kernel[:, center:center + 1] / center_scale
            horizontal = kernel[center:center + 1, :] / center_scale
            return convolve2d(
                convolve2d(plane, vertical, mode="same", boundary=boundary),
                horizontal,
                mode="same",
                boundary=boundary,
            )
        return convolve2d(plane, kernel, mode="same", boundary=boundary)

    if image.ndim == 2:
        return filter_plane(image)
    return np.stack([filter_plane(image[:, :, channel])
                     for channel in range(image.shape[2])], axis=2)
