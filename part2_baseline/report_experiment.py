"""Part 2 study: SIFT matching evaluated by retrieval on 30 HPatches scenes.

Run with `python main.py 2`.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

from part1_image_processing.resampling import (
    downsample,
    downsample_without_filter,
    upsample_bilinear,
    upsample_nearest,
)
from part2_baseline.dataset import (
    SELECTED_SCENES,
    download_hpatches,
    load_scenes,
    read_gray,
)
from part2_baseline.detector import detect
from part2_baseline.matcher import match, mutual_matches


MAX_FEATURES = 500
RATIO = 0.75
RATIO_SWEEP = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
SIGMA_SWEEP = np.round(np.arange(0.0, 3.0001, 0.2), 1)
TOP_N = 5
WORKERS = 3  # SIFT on a doubled image can need 2 GB per worker
CORRECT_WITHIN = 3.0  # pixels, against the known geometry
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "report_assets" / "part2"

SIMILARITIES = {
    "count": "Number of matches",
    "normalized": "Matches / keypoints",
    "distance": "Average match distance",
    "mean_descriptor": "Averaged descriptors",
}
HALF, DOUBLE = np.diag([0.5, 0.5, 1.0]), np.diag([2.0, 2.0, 1.0])
SHIFT = np.array([[1.0, 0, 1], [0, 1, 0], [0, 0, 1]])
VARIANTS = {
    "Down ×2, no filter": (downsample_without_filter, HALF),
    "Down ×2, σ = 0.7": (lambda image: downsample(image, 0.7), HALF),
    "Down ×2, σ = 1": (lambda image: downsample(image, 1.0), HALF),
    "Up ×2, nearest": (upsample_nearest, DOUBLE),
    "Up ×2, bilinear": (upsample_bilinear, DOUBLE),
    "Shift 1 px": (lambda image: np.pad(image, ((0, 0), (1, 0)), mode="reflect")[:, :-1], SHIFT),
}

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
GREEN, RED = "#00d24a", "#ff1f1f"  # correct and wrong matches


def transform_points(points, matrix):
    projected = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return projected[:, :2] / projected[:, 2:]


def correct_matches(points_a, points_b, matches, a_to_b):
    "Which matches agree with the known mapping from image a to image b."
    if not matches:
        return np.zeros(0, dtype=bool)
    index_a, index_b = np.array([m[:2] for m in matches]).T
    error = transform_points(points_a[index_a], a_to_b) - points_b[index_b]
    return np.linalg.norm(error, axis=1) <= CORRECT_WITHIN


def precision_per_query(scores, scenes):
    """Fraction of same-scene images in the top five, for every query row.

    Ties keep gallery order, which is alphabetical."""
    scores = np.array(scores, dtype=float)
    np.fill_diagonal(scores, -np.inf)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_N]
    return (scenes[top] == scenes[:, None]).mean(axis=1)


def grouped(values, scenes):
    illumination = np.char.startswith(scenes, "i_")
    return {"illumination": float(values[illumination].mean()),
            "viewpoint": float(values[~illumination].mean()),
            "overall": float(values.mean())}


_descriptors = None


def start_worker(descriptors):
    global _descriptors
    _descriptors = descriptors
    cv2.setNumThreads(1)


def compare_pair(pair):
    _, _, distance, ratio = mutual_matches(_descriptors[pair[0]], _descriptors[pair[1]])
    accepted = distance[ratio < RATIO]
    return ([int((ratio < r).sum()) for r in RATIO_SWEEP],
            float(accepted.mean()) if len(accepted) else np.inf)


def resampled_query(task):
    "Match one resampled image against the whole (untouched) gallery."
    index, path, name, source_points = task
    transform, matrix = VARIANTS[name]
    points, descriptors = detect(transform(read_gray(path)), MAX_FEATURES)
    counts = [len(match(descriptors, other, RATIO)) for other in _descriptors]
    to_source = match(descriptors, _descriptors[index], RATIO)
    correct = correct_matches(points, source_points, to_source, np.linalg.inv(matrix))
    return counts, len(points), int(correct.sum())


def sigma_matches(task):
    index, path, sigma = task
    image = read_gray(path)
    small = downsample_without_filter(image) if sigma == 0 else downsample(image, sigma)
    return len(match(detect(small, MAX_FEATURES)[1], _descriptors[index], RATIO))


def scene_mapping(image_a, image_b):
    "Ground-truth homography between two images of one HPatches scene."
    def from_first(image):
        number = image["path"].stem
        return (np.eye(3) if number == "1"
                else np.loadtxt(image["path"].parent / f"H_1_{number}"))
    return from_first(image_b) @ np.linalg.inv(from_first(image_a))


def compare_all(pool, images):
    size = len(images)
    counts = {r: np.zeros((size, size), dtype=int) for r in RATIO_SWEEP}
    distance = np.full((size, size), np.inf)
    pairs = list(combinations(range(size), 2))
    for (a, b), (pair_counts, mean_distance) in zip(
            pairs, pool.map(compare_pair, pairs, chunksize=64)):
        for r, value in zip(RATIO_SWEEP, pair_counts):
            counts[r][a, b] = counts[r][b, a] = value
        distance[a, b] = distance[b, a] = mean_distance
    keypoints = np.array([len(image["descriptors"]) for image in images])
    means = np.array([image["descriptors"].mean(axis=0) for image in images])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    return counts, {
        "count": counts[RATIO],
        "normalized": counts[RATIO] / np.minimum(keypoints[:, None], keypoints[None]),
        "distance": -distance,
        "mean_descriptor": means @ means.T,
    }


def resampling_study(pool, images, scenes, baseline_counts):
    paths = [image["path"] for image in images]
    rows = [{"query": "Untouched image", "keypoints": float(np.mean([len(i["points"]) for i in images])),
             "matches_to_original": "", "correct_percent": "",
             **grouped(precision_per_query(baseline_counts, scenes), scenes)}]
    for name in VARIANTS:
        tasks = [(i, paths[i], name, images[i]["points"]) for i in range(len(images))]
        counts, keypoints, correct = zip(*pool.map(resampled_query, tasks))
        counts = np.array(counts)
        to_source = np.diag(counts)
        rows.append({"query": name, "keypoints": float(np.mean(keypoints)),
                     "matches_to_original": float(to_source.mean()),
                     "correct_percent": 100 * sum(correct) / int(to_source.sum()),
                     **grouped(precision_per_query(counts, scenes), scenes)})
    curve = []
    for sigma in map(float, SIGMA_SWEEP):
        values = list(pool.map(sigma_matches, [(i, p, sigma) for i, p in enumerate(paths)]))
        curve.append({"sigma": sigma, "matches_to_original": float(np.mean(values))})
    return rows, curve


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


def figure_matrix(counts, path):
    fig, ax = plt.subplots(figsize=(9.5, 8.2), layout="constrained")
    shown = np.array(counts, dtype=float)
    np.fill_diagonal(shown, np.nan)
    picture = ax.imshow(np.log10(shown + 1), cmap="magma", interpolation="nearest")
    centres = np.arange(len(SELECTED_SCENES)) * 6 + 2.5
    ax.set_xticks(centres, SELECTED_SCENES, rotation=90, fontsize=8)
    ax.set_yticks(centres, SELECTED_SCENES, fontsize=8)
    ax.grid(False)
    for edge in (ax.axhline, ax.axvline):
        edge(89.5, color="white", lw=1, ls="--")
    ticks = [0, 3, 10, 30, 100, 300]
    bar = fig.colorbar(picture, ax=ax, shrink=0.8, label="Number of matches (log scale)")
    bar.set_ticks(np.log10(np.array(ticks) + 1), labels=ticks)
    save_figure(fig, path)


def figure_similarity_and_ratio(similarity_rows, ratio_rows, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained",
                                      width_ratios=(1.5, 1))
    x = np.arange(len(similarity_rows))
    for offset, group, color in ((-0.19, "illumination", ORANGE), (0.19, "viewpoint", BLUE)):
        bars = left.bar(x + offset, [row[group] for row in similarity_rows], 0.36,
                        color=color, label=group.capitalize())
        left.bar_label(bars, fmt="%.2f", padding=2, color=INK)
        right.plot([row["ratio"] for row in ratio_rows], [row[group] for row in ratio_rows],
                   "o-", color=color, label=group.capitalize())
    left.set_xticks(x, [row["similarity"] for row in similarity_rows])
    left.set(title="By similarity definition", ylabel="Precision@5", ylim=(0, 1.18))
    left.grid(False, axis="x")
    left.legend(ncols=2, loc="upper right")
    right.set(title="Number of matches, by ratio threshold", xlabel="Ratio threshold",
              ylabel="Precision@5 (axis from 0.9)", ylim=(0.9, 1.0))
    right.legend(loc="lower right")
    save_figure(fig, path)


def figure_resampling(rows, curve, path):
    rows = rows[1:]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained")
    bars = left.barh([row["query"] for row in rows], [row["matches_to_original"] for row in rows],
                     0.62, color=BLUE)
    left.bar_label(bars, fmt="%.0f", padding=4, color=INK)
    left.invert_yaxis()
    left.grid(False, axis="y")
    left.set(title="Matches between a resampled image and its original",
             xlabel="Mean matches (at most 500)", xlim=(0, MAX_FEATURES))
    right.plot([row["sigma"] for row in curve], [row["matches_to_original"] for row in curve],
               "o-", color=BLUE)
    best = max(curve, key=lambda row: row["matches_to_original"])
    right.axvline(best["sigma"], color=MUTED, lw=1.2, ls="--")
    right.annotate(f"most matches: σ = {best['sigma']:g}", (best["sigma"], 0), xytext=(8, 12),
                   textcoords="offset points", color=MUTED)
    right.set(title="Downsampling ×2: matches against prefilter σ", ylim=(0, None),
              xlabel="Prefilter σ (pixels)", ylabel="Mean matches to original")
    save_figure(fig, path)


def figure_matches(images, cases, path):
    fig, axes = plt.subplots(len(cases), 1, figsize=(13, 4.9 * len(cases)), layout="constrained")
    results = []
    for ax, (label, a, b) in zip(axes, cases):
        a, b = images[a], images[b]
        matches = match(a["descriptors"], b["descriptors"], RATIO)
        if a["scene_id"] == b["scene_id"]:
            correct = correct_matches(a["points"], b["points"], matches, scene_mapping(a, b))
        else:  # different scenes cannot have a correct match
            correct = np.zeros(len(matches), dtype=bool)
        pictures = []
        for image in (a, b):
            pictures.append(Image.open(image["path"]).convert("RGB"))
        height = max(p.height for p in pictures)
        offset = pictures[0].width + 20
        canvas = Image.new("RGB", (offset + pictures[1].width, height), "white")
        canvas.paste(pictures[0], (0, 0))
        canvas.paste(pictures[1], (offset, 0))
        ax.imshow(canvas)
        lines = np.array([(a["points"][i], b["points"][j] + [offset, 0])
                          for i, j, _ in matches]).reshape(-1, 2, 2)
        # white line under the red ones, because the wall is red too
        ax.add_collection(LineCollection(lines[~correct], colors="white", linewidths=4))
        for keep, color, width in ((correct, GREEN, 1.2), (~correct, RED, 2)):
            ax.add_collection(LineCollection(lines[keep], colors=color, linewidths=width))
            ax.plot(*lines[keep].reshape(-1, 2).T, "o", color=color, ms=4)
        ax.set_title(f"{label}: {a['scene_id']} / {a['path'].stem} and "
                     f"{b['scene_id']} / {b['path'].stem}. "
                     f"{len(matches)} matches, {int(correct.sum())} correct (green), "
                     f"{int((~correct).sum())} wrong (red)")
        ax.axis("off")
        results.append({"case": label, "image_a": f"{a['scene_id']}/{a['path'].stem}",
                        "image_b": f"{b['scene_id']}/{b['path'].stem}", "matches": len(matches),
                        "correct": int(correct.sum())})
    save_figure(fig, path)
    return results


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_report(output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    download_hpatches()
    images = load_scenes(SELECTED_SCENES)
    for image in images:
        image["points"], image["descriptors"] = detect(read_gray(image["path"]), MAX_FEATURES)
    scenes = np.array([image["scene_id"] for image in images])

    with ProcessPoolExecutor(WORKERS, initializer=start_worker,
                             initargs=([i["descriptors"] for i in images],)) as pool:
        counts, scores = compare_all(pool, images)
        resampling, curve = resampling_study(pool, images, scenes, counts[RATIO])

    similarity = [{"similarity": label, **grouped(precision_per_query(scores[key], scenes), scenes)}
                  for key, label in SIMILARITIES.items()]
    ratio = [{"ratio": r, **grouped(precision_per_query(counts[r], scenes), scenes)}
             for r in RATIO_SWEEP]
    per_query = precision_per_query(counts[RATIO], scenes)
    per_scene = []
    for scene in SELECTED_SCENES:
        inside = scenes == scene
        own = counts[RATIO][np.ix_(inside, inside)]
        per_scene.append({
            "scene": scene, "precision_at_5": float(per_query[inside].mean()),
            "mean_matches_same_scene": float(own[~np.eye(len(own), dtype=bool)].mean()),
            "mean_matches_other_scenes": float(counts[RATIO][np.ix_(inside, ~inside)].mean())})

    save_csv(output_dir / "similarity.csv", similarity)
    save_csv(output_dir / "ratio_sweep.csv", ratio)
    save_csv(output_dir / "per_scene.csv", per_scene)
    save_csv(output_dir / "resampling.csv", resampling)
    save_csv(output_dir / "sigma_matches.csv", curve)
    np.savetxt(output_dir / "match_counts.csv", counts[RATIO], fmt="%d", delimiter=",")

    set_style()
    index = {f"{i['scene_id']}/{i['path'].stem}": n for n, i in enumerate(images)}
    figure_matrix(counts[RATIO], output_dir / "fig5_match_matrix.png")
    figure_similarity_and_ratio(similarity, ratio, output_dir / "fig6_similarity_ratio.png")
    figure_resampling(resampling, curve, output_dir / "fig8_resampling.png")
    cases = [("Success", index["v_graffiti/1"], index["v_graffiti/2"]),
             ("Failure 1, same wall missed", index["v_graffiti/1"], index["v_graffiti/6"]),
             ("Failure 2, wrong object", index["v_graffiti/6"], index["v_laptop/3"])]
    examples = figure_matches(images, cases, output_dir / "fig7_matches.png")
    save_csv(output_dir / "examples.csv", examples)
