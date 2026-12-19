import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from part2_baseline.dataset import download_hpatches
from part2_baseline.detector import _get_cv2, detect
from part2_baseline.evaluation import evaluate
from part2_baseline.matcher import match
from part2_baseline.retrieval import SELECTED_SCENES, _load_hpatches_images


DEFAULT_VOCABULARY_SIZES = (32, 64, 128, 256, 512)


def _fit_vocabulary(descriptor_sets, vocabulary_size, max_training_descriptors, seed,
                    iterations=100):
    cv2 = _get_cv2()
    nonempty = [items for items in descriptor_sets if len(items)]
    if not nonempty:
        raise ValueError("Cannot build a visual vocabulary without descriptors")
    descriptors = np.concatenate(nonempty).astype(np.float32, copy=False)
    if len(descriptors) < vocabulary_size:
        raise ValueError(
            f"Vocabulary size {vocabulary_size} exceeds the {len(descriptors)} available descriptors"
        )

    rng = np.random.default_rng(seed)
    if len(descriptors) > max_training_descriptors:
        selected = rng.choice(len(descriptors), max_training_descriptors, replace=False)
        descriptors = descriptors[selected]

    cv2.setRNGSeed(int(seed))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, iterations, 0.1)
    _, _, centers = cv2.kmeans(
        np.ascontiguousarray(descriptors),
        vocabulary_size,
        None,
        criteria,
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    return centers.astype(np.float32, copy=False), len(descriptors)


def _assign_words(descriptors, centers):
    if not len(descriptors):
        return np.empty(0, dtype=np.int32)
    assignments = np.empty(len(descriptors), dtype=np.int32)
    for start in range(0, len(descriptors), 2048):
        stop = min(start + 2048, len(descriptors))
        distances = cdist(descriptors[start:stop], centers, metric="sqeuclidean")
        assignments[start:stop] = distances.argmin(axis=1)
    return assignments


def _tfidf_matrix(descriptor_sets, centers):
    histograms = np.zeros((len(descriptor_sets), len(centers)), dtype=np.float32)
    for image_index, descriptors in enumerate(descriptor_sets):
        words = _assign_words(descriptors, centers)
        if len(words):
            histograms[image_index] = np.bincount(
                words, minlength=len(centers)
            ).astype(np.float32) / len(words)

    document_frequency = np.count_nonzero(histograms, axis=0)
    inverse_document_frequency = np.log(
        (len(descriptor_sets) + 1) / (document_frequency + 1)
    ) + 1
    weighted = histograms * inverse_document_frequency
    norms = np.linalg.norm(weighted, axis=1, keepdims=True)
    np.divide(weighted, norms, out=weighted, where=norms > 0)
    return weighted


def _rank_bovw(image_records, vectors):
    similarities = vectors @ vectors.T
    rankings = []
    queries = []
    for query_index, query in enumerate(image_records):
        candidate_indices = [
            index for index in range(len(image_records)) if index != query_index
        ]
        ranked_indices = sorted(
            candidate_indices,
            key=lambda index: (-float(similarities[query_index, index]), image_records[index]["id"]),
        )
        ranked_ids = [image_records[index]["id"] for index in ranked_indices]
        relevant_ids = {
            image["id"] for image in image_records
            if image["scene_id"] == query["scene_id"] and image["id"] != query["id"]
        }
        change_type = "illumination" if query["scene_id"].startswith("i_") else "viewpoint"
        rankings.append({
            "relevant_ids": relevant_ids,
            "ranked_ids": ranked_ids,
            "change_type": change_type,
        })
        queries.append({
            "query_id": query["id"],
            "change_type": change_type,
            "ranked": [
                {"image_id": image_records[index]["id"],
                 "similarity": float(similarities[query_index, index])}
                for index in ranked_indices
            ],
        })
    return evaluate(rankings), queries


def _run_part2_baseline(image_records, ratio_threshold):
    started = time.perf_counter()
    ranking_inputs = []
    queries = []
    pair_scores = {}
    for query_index, query in enumerate(image_records):
        candidate_scores = []
        for candidate_index, candidate in enumerate(image_records):
            if candidate_index == query_index:
                continue
            pair_key = (min(query_index, candidate_index), max(query_index, candidate_index))
            if pair_key not in pair_scores:
                correspondences = match(
                    query["descriptors"], candidate["descriptors"], ratio_threshold
                )
                pair_scores[pair_key] = len(correspondences)
            candidate_scores.append({
                "image_id": candidate["id"],
                "match_count": pair_scores[pair_key],
            })
        ranked = sorted(candidate_scores, key=lambda item: (
            -item["match_count"], item["image_id"]
        ))
        relevant_ids = {
            image["id"] for image in image_records
            if image["scene_id"] == query["scene_id"] and image["id"] != query["id"]
        }
        change_type = "illumination" if query["scene_id"].startswith("i_") else "viewpoint"
        ranking_inputs.append({
            "relevant_ids": relevant_ids,
            "ranked_ids": [item["image_id"] for item in ranked],
            "change_type": change_type,
        })
        queries.append({
            "query_id": query["id"],
            "change_type": change_type,
            "ranked": ranked,
        })
    elapsed = time.perf_counter() - started
    return evaluate(ranking_inputs), queries, elapsed


def run_experiment(
    dataset_root="data/hpatches",
    vocabulary_sizes=DEFAULT_VOCABULARY_SIZES,
    max_features=500,
    ratio_threshold=0.75,
    scene_ids=SELECTED_SCENES,
    max_training_descriptors=50000,
    seed=0,
):
    """Compare SIFT pair matching with TF-IDF bag-of-visual-words retrieval."""
    if max_training_descriptors < 1:
        raise ValueError("max_training_descriptors must be positive")
    sizes = tuple(sorted(set(int(size) for size in vocabulary_sizes)))
    if not sizes or sizes[0] < 2:
        raise ValueError("vocabulary_sizes must contain integers of at least 2")

    images = _load_hpatches_images(dataset_root, scene_ids)
    feature_started = time.perf_counter()
    for image in images:
        with Image.open(image["path"]) as source:
            image_array = np.asarray(source.convert("RGB"))
        image["points"], image["descriptors"] = detect(image_array, max_features)
    feature_extraction_seconds = time.perf_counter() - feature_started
    descriptor_sets = [image["descriptors"] for image in images]

    baseline_metrics, baseline_queries, baseline_seconds = _run_part2_baseline(
        images, ratio_threshold
    )
    vocabulary_results = []
    for vocabulary_size in sizes:
        fit_started = time.perf_counter()
        centers, training_count = _fit_vocabulary(
            descriptor_sets, vocabulary_size, max_training_descriptors,
            seed + vocabulary_size,
        )
        fit_seconds = time.perf_counter() - fit_started

        encoding_started = time.perf_counter()
        vectors = _tfidf_matrix(descriptor_sets, centers)
        metrics, queries = _rank_bovw(images, vectors)
        encoding_and_ranking_seconds = time.perf_counter() - encoding_started
        vocabulary_results.append({
            "vocabulary_size": vocabulary_size,
            "training_descriptor_count": training_count,
            "metrics": metrics,
            "timing": {
                "kmeans_fit_seconds": fit_seconds,
                "encoding_and_ranking_seconds": encoding_and_ranking_seconds,
                "bovw_total_seconds": fit_seconds + encoding_and_ranking_seconds,
            },
            "queries": queries,
        })

    return {
        "settings": {
            "scene_ids": sorted({image["scene_id"] for image in images}),
            "scene_count": len({image["scene_id"] for image in images}),
            "image_count": len(images),
            "max_features": max_features,
            "ratio_threshold": ratio_threshold,
            "relevant_images_per_query": 5,
            "primary_metric": "precision_at_relevant_count",
            "tf_idf": "L1-normalized term frequency, smoothed log inverse document frequency, L2 normalization",
            "max_training_descriptors": max_training_descriptors,
            "random_seed": seed,
        },
        "shared_feature_extraction_seconds": feature_extraction_seconds,
        "part2_baseline": {
            "method": "SIFT mutual ratio-test pairwise match count (unordered pairs cached)",
            "timing_seconds": baseline_seconds,
            "metrics": baseline_metrics,
            "queries": baseline_queries,
        },
        "vocabulary_results": vocabulary_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare Part 2 matching with TF-IDF bag-of-visual-words retrieval."
    )
    parser.add_argument("dataset_root", nargs="?", default="data/hpatches")
    parser.add_argument("--vocabulary-sizes", nargs="+", type=int,
                        default=DEFAULT_VOCABULARY_SIZES)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--max-training-descriptors", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default="part3_bovw/results/bovw_retrieval.json")
    args = parser.parse_args()

    try:
        _get_cv2()
    except RuntimeError as error:
        parser.error(str(error))

    dataset_root = download_hpatches(args.dataset_root) if args.download else args.dataset_root
    result = run_experiment(
        dataset_root,
        args.vocabulary_sizes,
        args.max_features,
        args.ratio,
        max_training_descriptors=args.max_training_descriptors,
        seed=args.seed,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline": {
            "precision_at_5": result["part2_baseline"]["metrics"]["precision_at_relevant_count"],
            "mean_average_precision": result["part2_baseline"]["metrics"]["mean_average_precision"],
            "seconds": result["part2_baseline"]["timing_seconds"],
        },
        "vocabulary_results": [{
            "vocabulary_size": item["vocabulary_size"],
            "precision_at_5": item["metrics"]["precision_at_relevant_count"],
            "mean_average_precision": item["metrics"]["mean_average_precision"],
            "seconds": item["timing"]["bovw_total_seconds"],
        } for item in result["vocabulary_results"]],
        "results_file": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()