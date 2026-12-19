"""Part 3 (Track C) study: bag of visual words against pairwise matching.

Run with `python main.py 3`, after Part 2, which saves the pairwise match counts.
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from part2_baseline.dataset import SELECTED_SCENES, load_scenes, read_gray
from part2_baseline.detector import detect, ranked_keypoints
from part2_baseline.matcher import match
from part2_baseline.report_experiment import (
    BLUE, INK, MAX_FEATURES, MUTED, ORANGE, RATIO, TOP_N, WORKERS,
    save_figure, save_csv, set_style, correct_matches, grouped, precision_per_query,
    scene_mapping,
)
from part2_baseline.report_experiment import OUTPUT_DIR as PART2_DIR
from part3_bovw.vocabulary import (
    assign_words, inverse_document_frequency, learn_vocabulary, normalise, word_frequencies,
)


OUTPUT_DIR = PART2_DIR.parent / "part3"
VOCABULARY_SIZES = tuple(2 ** n for n in range(5, 15))  # 32 ... 16384
WORKING_SIZE = 2048  # later sizes gain little and cost far more per query
RERANK_DEPTHS = (10, 20, 40)
TIMED_QUERIES = 30
SEED = 0
AQUA = "#00b894"


def features(path):
    return detect(read_gray(path), MAX_FEATURES)


def load_images(pool):
    "The 30 test scenes, and the other scenes used only to learn words."
    everything = load_scenes()
    for image, (points, descriptors) in zip(
            everything, pool.map(features, [image["path"] for image in everything])):
        image["points"], image["descriptors"] = points, descriptors
    test = [image for image in everything if image["scene_id"] in SELECTED_SCENES]
    return test, [image for image in everything if image["scene_id"] not in SELECTED_SCENES]


def true_match_pairs(images):
    "Descriptor pairs known to show the same scene point in two images."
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
    "Random descriptor pairs from two different scenes."
    scene = np.repeat([image["scene_id"] for image in images],
                      [len(image["descriptors"]) for image in images])
    left, right = np.random.default_rng(SEED).integers(0, len(scene), (2, count))
    different = scene[left] != scene[right]
    return left[different], right[different]


def rerank(scores, counts, depth):
    "Keep the top `depth` of each ranking and reorder it by match count."
    scores = np.array(scores, dtype=float)
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    result = np.empty_like(scores)
    for query, ranked in enumerate(order):
        head = ranked[:depth]
        head = head[np.argsort(-counts[query, head], kind="stable")]
        result[query, np.concatenate([head, ranked[depth:]])] = -np.arange(len(ranked))
    return result


def encode(descriptor_sets, centres):
    "tf-idf vector of every image, and the tf-idf weight of every word."
    frequencies = np.array([word_frequencies(d, centres) for d in descriptor_sets])
    weights = inverse_document_frequency(frequencies)
    return normalise(frequencies * weights), weights


def shortlist_recall(scores, scenes, depth):
    "Fraction of the correct images that are among the first `depth` results."
    scores = np.array(scores, dtype=float)
    np.fill_diagonal(scores, -np.inf)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    return float((scenes[top] == scenes[:, None]).sum(axis=1).mean() / TOP_N)


def seconds_per_query(action, queries):
    started = time.perf_counter()
    for query in queries:
        action(query)
    return (time.perf_counter() - started) / len(queries)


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
    "Ten random words; for each, the closest patch from nine different scenes."
    owner = np.repeat(np.arange(len(images)), [len(i["descriptors"]) for i in images])
    scene = np.array([image["scene_id"] for image in images])[owner]
    everything = np.concatenate([image["descriptors"] for image in images])
    words = assign_words(everything, centres)
    distance = np.linalg.norm(everything - centres[words], axis=1)

    def patch(index):
        image = images[owner[index]]
        gray = read_gray(image["path"])
        return word_patch(gray, ranked_keypoints(gray, MAX_FEATURES)[index - image["offset"]])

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
    save_figure(fig, path)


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
    save_figure(fig, path)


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
    save_figure(fig, path)


def figure_rankings(images, query, rankings, path):
    "Top five of several methods for one query; `rankings` maps label to scores."
    fig, axes = plt.subplots(len(rankings), TOP_N + 1, figsize=(16, 2.7 * len(rankings)),
                             layout="constrained")
    for row, (label, scores) in zip(axes, rankings.items()):
        scores = np.array(scores[query], dtype=float)
        scores[query] = -np.inf
        for ax, index in zip(row, [query, *np.argsort(-scores, kind="stable")[:TOP_N]]):
            ax.imshow(Image.open(images[index]["path"]).convert("RGB"))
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
    save_figure(fig, path)


def run_report(output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = np.loadtxt(PART2_DIR / "match_counts.csv", delimiter=",")
    with ProcessPoolExecutor(WORKERS) as pool:
        images, others = load_images(pool)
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

    sources = {"own": everything, "other": np.concatenate([i["descriptors"] for i in others])}
    rows = []
    for size in VOCABULARY_SIZES:
        row = {"vocabulary": size}
        for source, training in sources.items():
            started = time.perf_counter()
            centres = learn_vocabulary(training, size, seed=SEED)
            build = time.perf_counter() - started
            vectors, weights = encode(descriptors, centres)
            similarity = vectors @ vectors.T
            row |= {f"{source}_{key}": value for key, value in grouped(
                precision_per_query(similarity, scenes), scenes).items()}
        # From here on: the vocabulary learned from other scenes.
        words = assign_words(everything, centres)
        if size == WORKING_SIZE:
            working_centres, scores = centres, similarity
        row |= {
            "same_word_true": float(np.mean(words[true_left] == words[true_right])),
            "same_word_unrelated": float(np.mean(words[random_left] == words[random_right])),
            "words_per_image": float((vectors > 0).sum(axis=1).mean()),
            "build_s": build,
            "query_ms": 1000 * seconds_per_query(
                lambda q: vectors @ normalise(
                    word_frequencies(descriptors[q], centres) * weights), timed)}
        rows.append(row)

    size = WORKING_SIZE
    words_ms = next(row["query_ms"] for row in rows if row["vocabulary"] == size)
    reranked = []
    for depth in RERANK_DEPTHS:
        extra = seconds_per_query(lambda q: compare(q, range(depth)), timed)
        reranked.append({
            "depth": depth, "vocabulary": size,
            **grouped(precision_per_query(rerank(scores, counts, depth), scenes), scenes),
            "shortlist_recall": shortlist_recall(scores, scenes, depth),
            "query_ms": words_ms + 1000 * extra})
    by_matching = precision_per_query(counts, scenes)
    by_words = precision_per_query(scores, scenes)
    per_scene = [{"scene": s, "matching": float(by_matching[scenes == s].mean()),
                  "bovw": float(by_words[scenes == s].mean())} for s in SELECTED_SCENES]

    save_csv(output_dir / "vocabulary_sweep.csv", rows)
    save_csv(output_dir / "reranking.csv", reranked)
    save_csv(output_dir / "baseline.csv", [baseline])
    save_csv(output_dir / "per_scene.csv", per_scene)

    set_style()
    figure_words(images, working_centres, output_dir / "fig9_words.png")
    figure_vocabulary(rows, baseline, output_dir / "fig10_vocabulary.png")
    figure_tradeoff(rows, reranked, baseline, output_dir / "fig11_tradeoff.png")
    # The query on which the two methods disagree most in favour of matching.
    query = int(np.argmax(by_matching - by_words))
    figure_rankings(images, query, {
        "Part 2: matching": counts, f"Bag of {size:,} words": scores,
        "Words + matching top 40": rerank(scores, counts, 40)}, output_dir / "fig12_rankings.png")
