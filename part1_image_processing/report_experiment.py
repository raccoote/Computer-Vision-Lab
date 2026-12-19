"""Part 1 study: aliasing versus blur when downsampling by two.

Run with `python main.py 1`.
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import map_coordinates

from part1_image_processing.gaussian import gaussian_filter, gaussian_kernel
from part1_image_processing.resampling import (
    downsample,
    downsample_without_filter,
    upsample_bilinear,
    upsample_nearest,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "images"
REPORT_ASSETS = PROJECT_ROOT / "report_assets" / "part1"
SIGMAS = np.round(np.arange(0.0, 3.0001, 0.1), 2)
IMAGE_SIZE = 512
NEW_NYQUIST = 0.25  # cycles per original pixel, after keeping every second pixel

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"

# (row, column) of the crop shown for each photograph
CROPS = {"Mesh": (190, 190), "Sagrada Família": (60, 150)}
CROP_SIZE = 128
CAT_CORNER = (0, 224)
WHISKERS = (40, 296, 216)  # row, column and size of the crop in the cat image
WHISKER_SIGMAS = (0.0, 0.6, 1.0, 2.0, 3.0)


def zone_plate(size=IMAGE_SIZE):
    """Rings whose frequency grows linearly from 0 at the centre to exactly
    0.5 cycles/pixel (Nyquist) at each edge, so the source is not aliased."""
    axis = np.arange(size) - size / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    return np.rint(127.5 + 127.5 * np.cos(np.pi * (x**2 + y**2) / size)).astype(np.uint8)


def load_gray(name, corner=None, size=IMAGE_SIZE):
    image = np.array(Image.open(IMAGE_DIR / name).convert("L"))
    top, left = corner or ((image.shape[0] - size) // 2, (image.shape[1] - size) // 2)
    return image[top:top + size, left:left + size]


def load_study_images():
    return {
        "Zone plate": zone_plate(),
        "Mesh": load_gray("grid.png"),
        "Sagrada Família": load_gray("spain.png"),
        "Cat": load_gray("bella.png", corner=CAT_CORNER),
    }


def split_bands(image):
    """Split into the part the half-size grid can represent and the rest.

    The image is mirrored first: a plain FFT would join opposite borders and
    count the jump between them as high-frequency detail.
    """
    image = image.astype(float)
    height, width = image.shape
    mirrored = np.pad(image, ((0, height), (0, width)), mode="symmetric")
    fy = np.abs(np.fft.fftfreq(2 * height))[:, None]
    fx = np.abs(np.fft.fftfreq(2 * width))[None, :]
    keep = (fy < NEW_NYQUIST) & (fx < NEW_NYQUIST)
    low = np.fft.ifft2(np.fft.fft2(mirrored) * keep).real[:height, :width]
    return low, image - low


def prefilter(image, sigma):
    if sigma == 0:
        return image.astype(float)
    return gaussian_filter(image, gaussian_kernel(2 * int(np.ceil(3 * sigma)) + 1, sigma))


def shrink(image, sigma):
    return downsample_without_filter(image) if sigma == 0 else downsample(image, sigma)


def rms(error):
    return np.sqrt(np.mean(error ** 2))


def psnr_from_rms(error):
    return 20 * np.log10(255 / error)


def sweep(image):
    """Filtering and subsampling are linear, so the error against the ideal
    result is exactly (blur of the low band) + (leakage of the high band)."""
    low, high = split_bands(image)
    ideal = low[::2, ::2]
    rows = []
    for sigma in map(float, SIGMAS):
        blur = prefilter(low, sigma)[::2, ::2] - ideal
        alias = prefilter(high, sigma)[::2, ::2]
        total = rms(blur + alias)
        rows.append({"sigma": sigma, "alias_rms": rms(alias), "blur_rms": rms(blur),
                     "total_rms": total, "psnr_db": psnr_from_rms(total)})
    return rows


def verify_against_libraries(image):
    source = image.astype(np.float64)
    rows = []
    for sigma in (0.6, 1.0, 2.0):
        size = 2 * int(np.ceil(3 * sigma)) + 1
        library = cv2.GaussianBlur(source, (size, size), sigma, borderType=cv2.BORDER_REFLECT)
        rows.append((f"Gaussian filter, sigma={sigma}", "cv2.GaussianBlur",
                     prefilter(source, sigma) - library))
        rows.append((f"Downsample x2, sigma={sigma}", "cv2.GaussianBlur + [::2]",
                     downsample(source, sigma) - library[::2, ::2]))
    doubled = (source.shape[1] * 2, source.shape[0] * 2)
    rows.append(("Nearest upsample x2", "cv2.resize (nearest)",
                 upsample_nearest(source)
                 - cv2.resize(source, doubled, interpolation=cv2.INTER_NEAREST)))
    # Same sample positions as ours: output pixel i reads input position i / 2.
    grid = np.mgrid[:doubled[1], :doubled[0]] / 2.0
    rows.append(("Bilinear upsample x2", "scipy.ndimage.map_coordinates (order 1)",
                 upsample_bilinear(source)
                 - map_coordinates(source, grid, order=1, mode="nearest")))
    return [{"operation": op, "reference": ref, "max_abs_error": float(np.abs(err).max())}
            for op, ref, err in rows]


def set_style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#bbbbbb",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "figure.facecolor": "white",
        "legend.frameon": False,
    })


def save_figure(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# interpolation="nearest", because matplotlib smooths the image and hides the aliasing
def show(img, title, ax, vmin=0, vmax=255):
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def figure_zone_plate(path):
    # A small plate drawn enlarged: a dense one would alias again on screen.
    image = zone_plate(128)
    versions = [("Original", image)] + [
        ("No filter" if s == 0 else f"σ = {s:g}", shrink(image, s)) for s in (0.0, 0.5, 1.0, 2.0)]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9), layout="constrained")
    for ax, (title, version) in zip(axes, versions):
        show(version, title, ax)
    half = image.shape[0] / 4
    axes[0].add_patch(Rectangle((half, half), 2 * half, 2 * half, fill=False,
                                ec=ORANGE, lw=2.5, ls="--"))
    save_figure(fig, path)


def figure_photos(images, best, path):
    fig, axes = plt.subplots(len(CROPS), 5, figsize=(15, 3.2 * len(CROPS)),
                             layout="constrained")
    for row, (name, (top, left)) in enumerate(CROPS.items()):
        image = images[name]
        big = np.s_[top:top + CROP_SIZE, left:left + CROP_SIZE]
        small = np.s_[top // 2:(top + CROP_SIZE) // 2, left // 2:(left + CROP_SIZE) // 2]
        show(image[big], f"{name}: original", axes[row, 0])
        show(shrink(image, 0)[small], "No filter", axes[row, 1])
        show(shrink(image, best[name])[small], f"Best σ = {best[name]:g}", axes[row, 2])
        show(shrink(image, 3.0)[small], "σ = 3", axes[row, 3])
        alias = np.abs(split_bands(image)[1][::2, ::2])[small]
        axes[row, 4].imshow(alias, cmap="magma", vmin=0, vmax=40, interpolation="nearest")
        axes[row, 4].set_title("Aliasing with no filter")
        axes[row, 4].axis("off")
    fig.colorbar(axes[0, 4].images[0], ax=axes[:, 4], shrink=0.6,
                 label="Absolute error (grey levels)")
    save_figure(fig, path)


def figure_cat(cat, path):
    "Whole cat on the left, her whiskers after downsampling on the right."
    fig = plt.figure(figsize=(15, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=(1.55, 1, 1, 1))
    top, left, size = WHISKERS

    photo = np.array(Image.open(IMAGE_DIR / "bella.png").convert("RGB"))
    ax = fig.add_subplot(grid[:, 0])
    show(photo, "Bella, the original photograph", ax)
    ax.add_patch(Rectangle((CAT_CORNER[1] + left, CAT_CORNER[0] + top), size, size,
                           fill=False, ec=ORANGE, lw=3))

    show(cat[top:top + size, left:left + size], "Original", fig.add_subplot(grid[0, 1]),
         vmin=40, vmax=190)
    for i, sigma in enumerate(WHISKER_SIGMAS, start=1):
        small = shrink(cat, sigma)
        crop = small[top // 2:(top + size) // 2, left // 2:(left + size) // 2]
        title = "No filter" if sigma == 0 else f"σ = {sigma:g}"
        show(crop, title, fig.add_subplot(grid[i // 3, i % 3 + 1]), vmin=40, vmax=190)
    save_figure(fig, path)


def figure_tradeoff(sweeps, best, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for ax, (name, rows) in zip(axes.flat, sweeps.items()):
        sigma = [r["sigma"] for r in rows]
        ax.plot(sigma, [r["alias_rms"] for r in rows], color=ORANGE, label="Aliasing")
        ax.plot(sigma, [r["blur_rms"] for r in rows], color=BLUE, label="Blur (lost detail)")
        ax.plot(sigma, [r["total_rms"] for r in rows], color=INK, label="Total error")
        optimum = min(rows, key=lambda r: r["total_rms"])
        ax.plot(optimum["sigma"], optimum["total_rms"], "o", color=INK, ms=9, mec="white", mew=2)
        ax.set(title=f"{name}: best σ = {best[name]:g}", xlabel="Prefilter σ (pixels)", xlim=(0, 3))
        ax.set_ylim(0, max(r["total_rms"] for r in rows) * 1.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMS error (grey levels)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    save_figure(fig, path)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_report(output_dir=REPORT_ASSETS):
    output_dir.mkdir(parents=True, exist_ok=True)
    images = load_study_images()
    sweeps = {name: sweep(image) for name, image in images.items()}
    best = {name: min(rows, key=lambda r: r["total_rms"])["sigma"]
            for name, rows in sweeps.items()}

    summary = []
    for name, rows in sweeps.items():
        by_sigma = {r["sigma"]: r for r in rows}
        naive, optimum = by_sigma[0.0], by_sigma[best[name]]
        summary.append({
            "image": name, "best_sigma": best[name],
            "psnr_no_filter_db": naive["psnr_db"], "psnr_best_db": optimum["psnr_db"],
            "psnr_sigma1_db": by_sigma[1.0]["psnr_db"], "psnr_sigma3_db": by_sigma[3.0]["psnr_db"],
            "gain_db": optimum["psnr_db"] - naive["psnr_db"],
            "alias_no_filter": naive["alias_rms"], "alias_best": optimum["alias_rms"],
            "blur_best": optimum["blur_rms"],
        })
    checks = verify_against_libraries(images["Cat"])

    save_csv(output_dir / "sigma_sweep.csv",
              [{"image": name, **row} for name, rows in sweeps.items() for row in rows])
    save_csv(output_dir / "summary.csv", summary)
    save_csv(output_dir / "library_checks.csv", checks)

    set_style()
    figure_zone_plate(output_dir / "fig2_zone_plate.png")
    figure_photos(images, best, output_dir / "fig3_photos.png")
    figure_tradeoff(sweeps, best, output_dir / "fig4_tradeoff.png")
    figure_cat(images["Cat"], output_dir / "fig1_cat.png")
