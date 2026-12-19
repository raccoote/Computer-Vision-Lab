import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.fft import fft2, fftshift, ifft2, ifftshift

from common.image_loader import load_image
from common.metrics import calculate_psnr
from part1_image_processing.resampling import (
    downsample,
    downsample_without_filter,
    upsample_bilinear,
    upsample_nearest,
)


RESULTS_DIR = "part1_image_processing/results"


def ideal_factor_two_downsample(image):
    height, width = image.shape
    if height % 2 or width % 2:
        raise ValueError("ideal reference requires even image dimensions")

    spectrum = fftshift(fft2(image.astype(np.float64)))
    small_height, small_width = height // 2, width // 2
    center_y, center_x = height // 2, width // 2
    cropped = spectrum[
        center_y - small_height // 2:center_y + small_height // 2,
        center_x - small_width // 2:center_x + small_width // 2,
    ]
    return np.real(ifft2(ifftshift(cropped))) / 4.0


def create_sigma_tradeoff_figure(output_path=f"{RESULTS_DIR}/sigma_tradeoff_circle.png"):
    image = np.asarray(Image.open("data/images/circle.png").convert("L"))
    ideal = ideal_factor_two_downsample(image)
    rgb_image = np.repeat(image[:, :, None], 3, axis=2)
    sigmas = np.round(np.arange(0.0, 5.01, 0.1), 2)
    rms_errors = []

    for sigma in sigmas:
        if sigma == 0:
            sampled = downsample_without_filter(rgb_image)[:, :, 0]
        else:
            sampled = downsample(rgb_image, sigma=sigma)[:, :, 0]
        rms_errors.append(
            float(np.sqrt(np.mean((sampled.astype(np.float64) - ideal) ** 2)))
        )

    best_index = int(np.argmin(rms_errors))
    best_sigma = float(sigmas[best_index])
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(sigmas, rms_errors, color="#176b87", linewidth=2.2)
    axis.axvline(
        best_sigma,
        color="#d1495b",
        linestyle="--",
        linewidth=1.5,
        label=f"best tested sigma = {best_sigma:.1f}",
    )
    axis.scatter([best_sigma], [rms_errors[best_index]], color="#d1495b", zorder=3)
    axis.set_xlabel("Gaussian sigma before 2x subsampling (pixels)")
    axis.set_ylabel("RMS error vs. ideal low-pass result (8-bit levels)")
    axis.set_title("Prefilter strength trade-off on the circle pattern")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return {
        "best_sigma": best_sigma,
        "best_rms_error": float(rms_errors[best_index]),
        "no_filter_rms_error": float(rms_errors[0]),
        "sigma_4_rms_error": float(rms_errors[int(np.where(sigmas == 4.0)[0][0])]),
    }


def create_interpolation_figure(output_path=f"{RESULTS_DIR}/interpolation_chess_current.png"):
    original = load_image("data/images/chess.png")
    reduced = downsample(original, sigma=1.0)
    height, width = original.shape[:2]
    nearest = upsample_nearest(reduced)[:height, :width]
    bilinear = upsample_bilinear(reduced)[:height, :width]
    nearest_psnr = calculate_psnr(original, nearest)
    bilinear_psnr = calculate_psnr(original, bilinear)

    original_float = original.astype(np.float64)
    nearest_error = np.abs(original_float - nearest.astype(np.float64)).mean(axis=2)
    bilinear_error = np.abs(original_float - bilinear.astype(np.float64)).mean(axis=2)

    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    first_row = [
        (original, "Original"),
        (nearest, f"Nearest-neighbour reconstruction (PSNR {nearest_psnr:.2f} dB)"),
        (bilinear, f"Bilinear reconstruction (PSNR {bilinear_psnr:.2f} dB)"),
    ]
    for axis, (image, title) in zip(axes[0], first_row):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")

    axes[1, 0].imshow(original)
    axes[1, 0].set_title("Original")
    axes[1, 0].axis("off")
    for axis, error, title in (
        (axes[1, 1], nearest_error, "Nearest-neighbour absolute error"),
        (axes[1, 2], bilinear_error, "Bilinear absolute error"),
    ):
        axis.imshow(error, cmap="magma", vmin=0)
        axis.set_title(title)
        axis.axis("off")

    axes[1, 0].text(
        0.5,
        -0.08,
        f"Bilinear improves PSNR by {bilinear_psnr - nearest_psnr:.2f} dB",
        transform=axes[1, 0].transAxes,
        ha="center",
        fontsize=11,
    )
    figure.suptitle("Factor-2 downsample and reconstruction: chess pattern", fontsize=15)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return {
        "nearest_psnr_db": float(nearest_psnr),
        "bilinear_psnr_db": float(bilinear_psnr),
        "bilinear_gain_db": float(bilinear_psnr - nearest_psnr),
        "original_shape": list(original.shape),
        "downsampled_shape": list(reduced.shape),
    }


def main():
    sigma_results = create_sigma_tradeoff_figure()
    interpolation_results = create_interpolation_figure()
    print("Sigma trade-off:", sigma_results)
    print("Interpolation:", interpolation_results)


if __name__ == "__main__":
    main()