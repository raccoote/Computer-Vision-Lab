"""Part 3 (Track C) study: bag of visual words against pairwise matching.

Run `python -m part2_baseline.report_experiment` first (it saves the pairwise
match counts), then `python -m part3_bovw.report_experiment`.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from part2_baseline.detector import detect
from part2_baseline.matcher import match
from part2_baseline.report_experiment import (
    BLUE, INK, MAX_FEATURES, MUTED, ORANGE, RATIO, TOP_N, WORKERS,
    _save, _save_csv, _style, correct_matches, grouped, precision_per_query,
    read_gray, scene_mapping,
)
from part2_baseline.report_experiment import OUTPUT_DIR as PART2_DIR
from part2_baseline.retrieval import SELECTED_SCENES, _load_hpatches_images
from part3_bovw.retrieval import _assign_words, _fit_vocabulary, _tfidf_matrix


OUTPUT_DIR = PART2_DIR.parent / "part3"
VOCABULARY_SIZES = tuple(2 ** n for n in range(5, 15))  # 32 ... 16384
TRAINING_DESCRIPTORS = 90_000
KMEANS_ITERATIONS = 20
WORKING_SIZE = 2048  # later sizes gain little and cost far more per query
RERANK_DEPTHS = (10, 20, 40)
TIMED_QUERIES = 30
SEED = 0
AQUA = "#00b894"


# ---------------------------------------------------------------- data

def _features(path):
    return detect(read_gray(path), MAX_FEATURES)


def load_images(dataset_root, pool):
    """The 30 test scenes, and the other scenes used only to learn words."""
    everything = _load_hpatches_images(dataset_root, None)
    for image, (points, descriptors) in zip(
            everything, pool.map(_features, [image["path"] for image in everything])):
        image["points"], image["descriptors"] = points, descriptors
    test = [image for image in everything if image["scene_id"] in SELECTED_SCENES]
    return test, [image for image in everything if image["scene_id"] not in SELECTED_SCENES]


# ---------------------------------------------------------------- measurements

def true_match_pairs(images):
    """Descriptor pairs known to show the same scene point in two images."""
    left, right = [], []
    for a, first in enumerate(images):
        for second in images[a + 1:]:
            if first["scene_id"] != second["scene_id"]:
                continue
            pairs = match(first["descriptors"], second["descriptors"], RATIO)
            good = correct_matches(first["points"], second["points"], pairs,
                                   scene_mapping(first, second))
            for (i, j, _), keep in zip(pairs, good):
                if keep:
                    left.append(first["offset"] + i)
                    right.append(second["offset"] + j)
    return np.array(left), np.array(right)


def unrelated_pairs(images, count=300_000):
    """Random descriptor pairs from two different scenes."""
    scene = np.repeat([image["scene_id"] for image in images],
                      [len(image["descriptors"]) for image in images])
    left, right = np.random.default_rng(SEED).integers(0, len(scene), (2, count))
    different = scene[left] != scene[right]
    return left[different], right[different]


def rerank(scores, counts, depth):
    """Keep the top `depth` of each ranking and reorder it by match count."""
    scores = np.array(scores, dtype=np.float64)
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    result = np.empty_like(scores)
    for query, ranked in enumerate(order):
        head = ranked[:depth]
        head = head[np.argsort(-counts[query, head], kind="stable")]
        result[query, np.concatenate([head, ranked[depth:]])] = -np.arange(len(ranked))
    return result


def seconds_per_query(action, queries):
    started = time.perf_counter()
    for query in queries:
        action(query)
    return (time.perf_counter() - started) / len(queries)


# ---------------------------------------------------------------- figures

def word_patch(image, keypoint, size=48):
    """The oriented, scaled window that SIFT describes, at normalised contrast
    (SIFT ignores brightness and contrast too)."""
    large = 4 * size
    matrix = cv2.getRotationMatrix2D(keypoint.pt, keypoint.angle, large / (6 * keypoint.size))
    matrix[:, 2] += large / 2 - np.array(keypoint.pt)
    patch = cv2.warpAffine(image, matrix, (large, large), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA).astype(float)
    return np.clip(128 + 50 * (patch - patch.mean()) / max(patch.std(), 1), 0, 255)


def figure_words(images, centres, path, rows=5, columns=9):
    """Ten random words; for each, the closest patch from nine different scenes."""
    owner = np.repeat(np.arange(len(images)), [len(i["descriptors"]) for i in images])
    scene = np.array([image["scene_id"] for image in images])[owner]
    everything = np.concatenate([image["descriptors"] for image in images])
    words = _assign_words(everything, centres)
    distance = np.linalg.norm(everything - centres[words], axis=1)
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)

    def patch(index):
        image = images[owner[index]]
        gray = read_gray(image["path"])
        found = sift.detect(gray, None)
        ranked = sorted(range(len(found)), key=lambda n: (-found[n].response, n))
        return word_patch(gray, found[ranked[index - image["offset"]]])

    chosen = []
    for word in np.random.default_rng(SEED).permutation(len(centres)):
        members = np.flatnonzero(words == word)
        members = members[np.argsort(distance[members])]
        first = np.unique(scene[members], return_index=True)[1]
        if len(first) >= columns:
            chosen.append(members[np.sort(first)[:columns]])
        if len(chosen) == 2 * rows:
            break
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained")
    for ax, group in zip(axes, (chosen[:rows], chosen[rows:])):
        sheet = np.full((rows * 56 - 8, columns * 50 - 2), 255.0)
        for row, members in enumerate(group):
            for column, member in enumerate(members):
                sheet[row * 56:row * 56 + 48, column * 50:column * 50 + 48] = patch(member)
        ax.imshow(sheet, cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
    _save(fig, path)


def figure_vocabulary(rows, baseline, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    sizes = [row["vocabulary"] for row in rows]
    for ax, group in zip(axes, ("illumination", "viewpoint")):
        ax.axhline(baseline[group], color=INK, ls="--", lw=1.5, label="Part 2: matching every pair")
        ax.plot(sizes, [row[f"own_{group}"] for row in rows], "o-", color=BLUE,
                label="Words learned from the test images")
        ax.plot(sizes, [row[f"other_{group}"] for row in rows], "o-", color=ORANGE,
                label="Words learned from other scenes")
        ax.set(title=f"{group.capitalize()} scenes", ylabel="Precision@5", ylim=(0.5, 1.02))
    axes[0].legend(loc="lower right", fontsize=9.5)
    axes[2].plot(sizes, [row["same_word_true"] for row in rows], "o-", color=AQUA,
                 label="Same scene point in two images")
    axes[2].plot(sizes, [row["same_word_unrelated"] for row in rows], "o-", color=MUTED,
                 label="Unrelated points")
    axes[2].set(title="Chance that two descriptors share a word", ylabel="Probability (log scale)",
                yscale="log")
    axes[2].legend(loc="lower left", fontsize=9.5)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes[::2], [f"{size:,}" for size in sizes[::2]])
        ax.set_xlabel("Vocabulary size (log scale)")
    _save(fig, path)


def figure_tradeoff(rows, reranked, baseline, path):
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    ax.plot([r["query_ms"] for r in rows], [r["other_overall"] for r in rows], "o-", color=BLUE,
            label="Bag of words (label: vocabulary size)")
    for row in rows:
        ax.annotate(f"{row['vocabulary']:,}", (row["query_ms"], row["other_overall"]),
                    xytext=(6, -13), textcoords="offset points", color=MUTED, fontsize=9.5)
    ax.plot([r["query_ms"] for r in reranked], [r["overall"] for r in reranked], "s-",
            color=ORANGE, label="Bag of words + matching the top R")
    for row in reranked:
        ax.annotate(f"R = {row['depth']}", (row["query_ms"], row["overall"]), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=MUTED, fontsize=9.5)
    ax.plot(baseline["query_ms"], baseline["overall"], "D", color=INK, ms=9,
            label="Part 2: matching every pair")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set(xlabel="Time to rank one query (ms, log scale)", ylabel="Precision@5",
           ylim=(None, 1.01))
    ax.legend(loc="lower right")
    _save(fig, path)


def figure_scenes(rows, size, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained", sharex=True)
    for ax, prefix, title in zip(axes, ("i_", "v_"), ("Illumination scenes", "Viewpoint scenes")):
        shown = sorted((r for r in rows if r["scene"].startswith(prefix)),
                       key=lambda r: (r["bovw"] - r["matching"], r["scene"]), reverse=True)
        y = np.arange(len(shown))
        ax.hlines(y, [r["matching"] for r in shown], [r["bovw"] for r in shown],
                  color="#bbbbbb", lw=2)
        ax.plot([r["matching"] for r in shown], y, "D", color=INK, ms=9, label="Part 2: matching")
        ax.plot([r["bovw"] for r in shown], y, "o", color=BLUE, ms=7, mec="white",
                label=f"Bag of {size:,} words")
        ax.set_yticks(y, [r["scene"] for r in shown])
        ax.set(title=title, xlabel="Precision@5")
        ax.grid(False, axis="y")
    axes[0].legend(loc="lower left")
    _save(fig, path)


def figure_rankings(images, query, rankings, path):
    """Top five of several methods for one query; `rankings` maps label to scores."""
    fig, axes = plt.subplots(len(rankings), TOP_N + 1, figsize=(16, 2.7 * len(rankings)),
                             layout="constrained")
    for row, (label, scores) in zip(axes, rankings.items()):
        scores = np.array(scores[query], dtype=np.float64)
        scores[query] = -np.inf
        for ax, index in zip(row, [query, *np.argsort(-scores, kind="stable")[:TOP_N]]):
            with Image.open(images[index]["path"]) as source:
                ax.imshow(source.convert("RGB"))
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            name = f"{images[index]['scene_id']} / {images[index]['path'].stem}"
            if index == query:
                ax.set_title(f"{label}\nquery: {name}", fontsize=10.5, weight="bold")
                continue
            good = images[index]["scene_id"] == images[query]["scene_id"]
            ax.set_title(f"{'✓' if good else '✗'} {name}", fontsize=10.5)
            for spine in ax.spines.values():
                spine.set(visible=True, color="#0ca30c" if good else "#d03b3b", linewidth=5)
    _save(fig, path)


# ---------------------------------------------------------------- report

def run_report(dataset_root="data/hpatches", output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = np.loadtxt(PART2_DIR / "match_counts.csv", delimiter=",")
    with ProcessPoolExecutor(WORKERS) as pool:
        images, others = load_images(dataset_root, pool)
    scenes = np.array([image["scene_id"] for image in images])
    offset = 0
    for image in images:
        image["offset"] = offset
        offset += len(image["descriptors"])
    descriptors = [image["descriptors"] for image in images]
    everything = np.concatenate(descriptors)
    true_left, true_right = true_match_pairs(images)
    random_left, random_right = unrelated_pairs(images)

    timed = np.random.default_rng(SEED).choice(len(images), TIMED_QUERIES, replace=False)
    compare = lambda query, gallery: [match(descriptors[query], descriptors[g], RATIO)
                                      for g in gallery]
    match_seconds = seconds_per_query(
        lambda q: compare(q, [g for g in range(len(images)) if g != q]), timed)
    baseline = {**grouped(precision_per_query(counts, scenes), scenes),
                "query_ms": 1000 * match_seconds}
    print("Part 2", baseline, flush=True)

    rows, scores_by_size = [], {}
    for size in VOCABULARY_SIZES:
        row = {"vocabulary": size}
        for source, sets in (("own", descriptors), ("other", [i["descriptors"] for i in others])):
            started = time.perf_counter()
            centres, _ = _fit_vocabulary(sets, size, TRAINING_DESCRIPTORS, SEED, KMEANS_ITERATIONS)
            build = time.perf_counter() - started
            vectors = _tfidf_matrix(descriptors, centres)
            scores = vectors @ vectors.T
            row |= {f"{source}_{k}": v
                    for k, v in grouped(precision_per_query(scores, scenes), scenes).items()}
        # From here on: the vocabulary learned from other scenes.
        words = _assign_words(everything, centres)
        row |= {
            "same_word_true": float(np.mean(words[true_left] == words[true_right])),
            "same_word_unrelated": float(np.mean(words[random_left] == words[random_right])),
            "words_per_image": float((vectors > 0).sum(axis=1).mean()),
            "build_s": build,
            "query_ms": 1000 * seconds_per_query(
                lambda q: vectors @ _tfidf_matrix([descriptors[q]], centres)[0], timed)}
        rows.append(row)
        scores_by_size[size] = scores
        if size == WORKING_SIZE:
            working_centres = centres
        print(row, flush=True)

    size, scores = WORKING_SIZE, scores_by_size[WORKING_SIZE]
    words_ms = next(row["query_ms"] for row in rows if row["vocabulary"] == size)
    reranked, reordered = [], {}
    for depth in RERANK_DEPTHS:
        reordered[depth] = rerank(scores, counts, depth)
        extra = seconds_per_query(lambda q: compare(q, range(depth)), timed)
        reranked.append({"depth": depth, "vocabulary": size,
                         **grouped(precision_per_query(reordered[depth], scenes), scenes),
                         "query_ms": words_ms + 1000 * extra})
    by_matching = precision_per_query(counts, scenes)
    by_words = precision_per_query(scores, scenes)
    per_scene = [{"scene": s, "matching": float(by_matching[scenes == s].mean()),
                  "bovw": float(by_words[scenes == s].mean())} for s in SELECTED_SCENES]

    _save_csv(output_dir / "vocabulary_sweep.csv", rows)
    _save_csv(output_dir / "reranking.csv", reranked)
    _save_csv(output_dir / "baseline.csv", [baseline])
    _save_csv(output_dir / "per_scene.csv", per_scene)

    _style()
    figure_words(images, working_centres, output_dir / "fig12_words.png")
    figure_vocabulary(rows, baseline, output_dir / "fig13_vocabulary.png")
    figure_tradeoff(rows, reranked, baseline, output_dir / "fig15_tradeoff.png")
    figure_scenes(per_scene, size, output_dir / "fig14_scenes.png")
    # The query on which the two methods disagree most in favour of matching.
    query = int(np.argmax(by_matching - by_words))
    figure_rankings(images, query, {
        "Part 2: matching": counts, f"Bag of {size:,} words": scores,
        "Words + matching top 40": reordered[40]}, output_dir / "fig16_rankings.png")
    return {"baseline": [baseline], "vocabulary": rows, "reranking": reranked,
            "per_scene": per_scene}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", nargs="?", default="data/hpatches")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    for title, rows in run_report(args.dataset_root).items():
        print(f"\n{title}")
        for row in rows:
            print("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()))


if __name__ == "__main__":
    main()
