"""Part 1 study: aliasing versus blur when downsampling by two.

Run with `python -m part1_image_processing.report_figures`.
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.metrics import structural_similarity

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
# Whisker views inside the cat image: (row, column, size)
WHISKERS, WHISKER_TIP = (40, 296, 216), (54, 326, 64)
WHISKER_SIGMAS = (0.0, 0.6, 1.0, 2.0)


# ---------------------------------------------------------------- images

def zone_plate(size=IMAGE_SIZE):
    """Rings whose frequency grows linearly from 0 at the centre to exactly
    0.5 cycles/pixel (Nyquist) at each edge, so the source is not aliased."""
    axis = np.arange(size) - size / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    return np.rint(127.5 + 127.5 * np.cos(np.pi * (x**2 + y**2) / size)).astype(np.uint8)


def _load_gray_crop(name, corner=None, size=IMAGE_SIZE):
    with Image.open(IMAGE_DIR / name) as source:
        image = np.asarray(source.convert("L"), dtype=np.uint8)
    top, left = corner or ((image.shape[0] - size) // 2, (image.shape[1] - size) // 2)
    return np.ascontiguousarray(image[top:top + size, left:left + size])


def load_study_images():
    return {
        "Zone plate": zone_plate(),
        "Mesh": _load_gray_crop("grid.png"),
        "Sagrada Família": _load_gray_crop("spain.png"),
        "Cat": _load_gray_crop("bella.png", corner=(0, 224)),  # whiskers on a plain background
    }


# ---------------------------------------------------------------- measurements

def split_bands(image):
    """Split into the part the half-size grid can represent and the rest.

    The image is mirrored first: a plain FFT would join opposite borders and
    count the jump between them as high-frequency detail.
    """
    image = np.asarray(image, dtype=np.float64)
    height, width = image.shape
    mirrored = np.pad(image, ((0, height), (0, width)), mode="symmetric")
    fy = np.abs(np.fft.fftfreq(2 * height))[:, None]
    fx = np.abs(np.fft.fftfreq(2 * width))[None, :]
    keep = (fy < NEW_NYQUIST) & (fx < NEW_NYQUIST)
    low = np.fft.ifft2(np.fft.fft2(mirrored) * keep).real[:height, :width]
    return low, image - low


def prefilter(image, sigma):
    if sigma == 0:
        return np.asarray(image, dtype=np.float64)
    return gaussian_filter(image, gaussian_kernel(2 * int(np.ceil(3 * sigma)) + 1, sigma))


def shrink(image, sigma):
    return downsample_without_filter(image) if sigma == 0 else downsample(image, sigma)


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


def psnr_from_rms(error):
    return float("inf") if error == 0 else float(20 * np.log10(255.0 / error))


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


def alias_concentration(image, fraction=0.1):
    """Share of naive aliasing energy inside the `fraction` of output pixels
    with the strongest local gradient."""
    alias = split_bands(image)[1][::2, ::2] ** 2
    gy, gx = np.gradient(np.asarray(image, dtype=np.float64))
    strength = (gx**2 + gy**2)[::2, ::2]
    return float(alias[strength >= np.quantile(strength, 1 - fraction)].sum() / alias.sum())


def whisker_profile(cat, sigma):
    """Brightness above background along one whisker in the halved image."""
    top, left, _ = WHISKERS
    small = shrink(cat, sigma).astype(np.float64)
    column, rows, contrast = left + 70, np.arange(top + 64, top + 152, 2), []
    for y in range(top + 40, top + 152):  # follow the ridge down from the tip
        window = cat[y, column - 2:column + 3].astype(int)
        column += int(np.argmax(window)) - 2
        if y in rows:
            centre = column // 2
            line = small[y // 2, centre - 8:centre + 9]
            contrast.append(line[6:11].max() - np.median(line))
    return (rows - top) / 2 - 10, np.asarray(contrast)


def round_trip(name, image, best_sigma):
    rows = []
    for sigma in sorted({0.0, best_sigma, 1.0}):
        small = shrink(image, sigma)
        for method, enlarge in (("nearest", upsample_nearest), ("bilinear", upsample_bilinear)):
            result = enlarge(small)
            rows.append({
                "image": name, "sigma": sigma, "best_sigma": sigma == best_sigma,
                "method": method,
                "psnr_db": psnr_from_rms(rms(image.astype(float) - result)),
                "ssim": float(structural_similarity(image, result, data_range=255)),
            })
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


# ---------------------------------------------------------------- figures

def _style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#bbbbbb",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "figure.facecolor": "white",
        "legend.frameon": False,
    })


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _show(ax, image, title="", **options):
    ax.imshow(image, **{"cmap": "gray", "vmin": 0, "vmax": 255,
                        "interpolation": "nearest", **options})
    ax.set_title(title)
    ax.axis("off")


def figure_theory(path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    t = np.linspace(0, 20, 1000)
    samples = np.arange(0, 21, 2)
    left.plot(t, np.cos(2 * np.pi * 0.4 * t), color="#b5b5b5", lw=1.5,
              label="True signal, 0.4 cycles/px")
    left.plot(t, np.cos(2 * np.pi * 0.1 * t), color=ORANGE,
              label="What the samples describe, 0.1 cycles/px")
    left.plot(samples, np.cos(2 * np.pi * 0.4 * samples), "o", color=INK, ms=7,
              label="Every second pixel")
    left.set(title="Aliasing: a fine pattern turns into a coarse one",
             xlabel="Position (original pixels)", ylabel="Intensity", ylim=(-1.15, 1.9),
             yticks=[-1, 0, 1], xticks=range(0, 21, 4))
    left.legend(loc="upper right", fontsize=9.5)

    f = np.linspace(0, 0.5, 400)
    right.axvspan(NEW_NYQUIST, 0.5, color=ORANGE, alpha=0.10, lw=0)
    right.text(0.375, 1.05, "folds back as aliasing", ha="center", color=MUTED)
    right.text(0.125, 1.05, "survives subsampling", ha="center", color=MUTED)
    right.plot([0, 0.25, 0.25, 0.5], [1, 1, 0, 0], color=INK, lw=1.5, ls="--",
               label="Ideal low-pass")
    for sigma, color in ((0.5, "#8fbdf0"), (1.0, BLUE), (2.0, "#0f3f7a")):
        right.plot(f, np.exp(-2 * np.pi**2 * sigma**2 * f**2), color=color,
                   label=f"Gaussian σ = {sigma:g}")
    right.set(title="No Gaussian cuts sharply at the new limit", ylim=(0, 1.13), xlim=(0, 0.5),
              xlabel="Frequency (cycles per original pixel)", ylabel="Fraction kept")
    right.legend(loc="upper right", bbox_to_anchor=(1, 0.9), fontsize=9.5)
    _save(fig, path)


def figure_zone_plate(path):
    # A small plate drawn enlarged: a dense one would alias again on screen.
    image = zone_plate(128)
    versions = [("Original", image)] + [
        ("No filter" if s == 0 else f"σ = {s:g}", shrink(image, s)) for s in (0.0, 0.5, 1.0, 2.0)]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9), layout="constrained")
    for ax, (title, version) in zip(axes, versions):
        _show(ax, version, title)
    half = image.shape[0] / 4
    axes[0].add_patch(Rectangle((half, half), 2 * half, 2 * half, fill=False,
                                ec=ORANGE, lw=2.5, ls="--"))
    _save(fig, path)


def figure_photos(images, best, path):
    fig, axes = plt.subplots(len(CROPS), 5, figsize=(15, 3.2 * len(CROPS)),
                             layout="constrained")
    for row, (name, (top, left)) in enumerate(CROPS.items()):
        image = images[name]
        big = np.s_[top:top + CROP_SIZE, left:left + CROP_SIZE]
        small = np.s_[top // 2:(top + CROP_SIZE) // 2, left // 2:(left + CROP_SIZE) // 2]
        _show(axes[row, 0], image[big], f"{name}: original")
        _show(axes[row, 1], shrink(image, 0)[small], "No filter")
        _show(axes[row, 2], shrink(image, best[name])[small], f"Best σ = {best[name]:g}")
        _show(axes[row, 3], shrink(image, 3.0)[small], "σ = 3")
        alias = np.abs(split_bands(image)[1][::2, ::2])[small]
        axes[row, 4].imshow(alias, cmap="magma", vmin=0, vmax=40, interpolation="nearest")
        axes[row, 4].set_title("Aliasing with no filter")
        axes[row, 4].axis("off")
    fig.colorbar(axes[0, 4].images[0], ax=axes[:, 4], shrink=0.6,
                 label="Absolute error (grey levels)")
    _save(fig, path)


def figure_whiskers(cat, path):
    fig = plt.figure(figsize=(15, 9.6), layout="constrained")
    grid = fig.add_gridspec(3, 5, height_ratios=(1, 1, 0.85))
    versions = [("Original", cat, 1)] + [
        ("No filter" if s == 0 else f"σ = {s:g}", shrink(cat, s), 2) for s in WHISKER_SIGMAS]
    for column, (title, version, step) in enumerate(versions):
        for row, (top, left, size) in enumerate((WHISKERS, WHISKER_TIP)):
            ax = fig.add_subplot(grid[row, column])
            view = version[top // step:(top + size) // step, left // step:(left + size) // step]
            _show(ax, view, title if row == 0 else "Whisker tip", vmin=40, vmax=190)
            if row == 0:
                ax.add_patch(Rectangle(
                    ((WHISKER_TIP[1] - left) / step, (WHISKER_TIP[0] - top) / step),
                    WHISKER_TIP[2] / step, WHISKER_TIP[2] / step, fill=False, ec=ORANGE, lw=2))
    ax = fig.add_subplot(grid[2, :])
    for sigma, color in zip(WHISKER_SIGMAS, (ORANGE, "#8fbdf0", BLUE, "#0f3f7a")):
        distance, contrast = whisker_profile(cat, sigma)
        ax.plot(distance, contrast, color=color,
                label="No filter" if sigma == 0 else f"σ = {sigma:g}")
    ax.set(title="Brightness along the whisker, above its background",
           xlabel="Rows below the tip (halved image)", ylabel="Grey levels")
    ax.set_ylim(bottom=0)
    ax.legend(ncols=4, loc="upper left")
    _save(fig, path)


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
    _save(fig, path)


def figure_upsampling(images, best, path):
    names = ["Mesh", "Sagrada Família"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5), layout="constrained")
    for row, name in enumerate(names):
        top, left = CROPS[name]
        crop = np.s_[top:top + 64, left:left + 64]
        image, small = images[name], shrink(images[name], best[name])
        _show(axes[row, 0], image[crop], f"{name}: original")
        for column, (title, enlarge) in enumerate((("Nearest", upsample_nearest),
                                                   ("Bilinear", upsample_bilinear)), 1):
            result = enlarge(small)
            _show(axes[row, column], result[crop], title)
            axes[row, column + 2].imshow(np.abs(image.astype(float) - result)[crop],
                                         cmap="magma", vmin=0, vmax=80, interpolation="nearest")
            axes[row, column + 2].set_title(f"{title}: error")
            axes[row, column + 2].axis("off")
    fig.colorbar(axes[0, 4].images[0], ax=axes[:, 4], shrink=0.7,
                 label="Absolute error (grey levels)")
    _save(fig, path)


# ---------------------------------------------------------------- report

def _save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_report(output_dir=REPORT_ASSETS):
    output_dir = Path(output_dir)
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
            "alias_in_top10pct_gradient": alias_concentration(images[name]),
        })
    trips = [row for name, image in images.items()
             for row in round_trip(name, image, best[name])]
    # 8 px squares aligned with the sampling grid: the case that favours nearest.
    checker = (np.indices((IMAGE_SIZE, IMAGE_SIZE)) // 8).sum(axis=0) % 2 * 255
    trips += round_trip("Aligned checkerboard", checker.astype(np.uint8), 0.0)
    whiskers = []
    for sigma in map(float, SIGMAS):
        contrast = whisker_profile(images["Cat"], sigma)[1]
        whiskers.append({"sigma": sigma, "mean_contrast": float(contrast.mean()),
                         "variation": float(contrast.std() / contrast.mean()),
                         "min_contrast": float(contrast.min()),
                         "max_contrast": float(contrast.max())})
    checks = verify_against_libraries(images["Cat"])

    _save_csv(output_dir / "sigma_sweep.csv",
              [{"image": name, **row} for name, rows in sweeps.items() for row in rows])
    _save_csv(output_dir / "summary.csv", summary)
    _save_csv(output_dir / "round_trip.csv", trips)
    _save_csv(output_dir / "whisker.csv", whiskers)
    _save_csv(output_dir / "library_checks.csv", checks)

    _style()
    figure_theory(output_dir / "fig1_theory.png")
    figure_zone_plate(output_dir / "fig2_zone_plate.png")
    figure_photos(images, best, output_dir / "fig3_photos.png")
    figure_tradeoff(sweeps, best, output_dir / "fig5_tradeoff.png")
    figure_whiskers(images["Cat"], output_dir / "fig4_whiskers.png")
    figure_upsampling(images, best, output_dir / "fig6_upsampling.png")
    return {"summary": summary, "whisker": whiskers, "round_trip": trips, "checks": checks}


def main():
    plt.switch_backend("Agg")
    for title, rows in create_report().items():
        print(f"\n{title}")
        for row in rows:
            print("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()))
    print(f"\nSaved figures and tables under {REPORT_ASSETS}")


if __name__ == "__main__":
    main()
