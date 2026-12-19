import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from part1_image_processing.resampling import (
    downsample,
    downsample_without_filter,
    upsample_bilinear,
    upsample_nearest,
)
from part2_baseline.detector import detect
from part2_baseline.matcher import match
from part2_baseline.retrieval import SELECTED_SCENES, _load_hpatches_images


def _make_variants(original):
    height, width = original.shape[:2]
    shifted = cv2.warpAffine(
        original,
        np.float32([[1, 0, 1], [0, 1, 0]]),
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return {
        "downsample_filtered": downsample(original, sigma=1.0, kernel_size=3),
        "downsample_unfiltered": downsample_without_filter(original),
        "upsample_nearest": upsample_nearest(original),
        "upsample_bilinear": upsample_bilinear(original),
        "shift_right_1px": shifted,
    }


def _rank_transformed_query(query_descriptors, gallery, source_id, ratio_threshold):
    ranked = {"match_count": [], "normalized_match_count": []}
    direct_matches = None

    for candidate in gallery:
        correspondences = match(
            query_descriptors, candidate["descriptors"], ratio_threshold
        )
        count = len(correspondences)
        denominator = min(len(query_descriptors), len(candidate["descriptors"]))
        candidate_scores = {
            "image_id": candidate["id"],
            "match_count": count,
            "normalized_match_count": count / denominator if denominator else 0.0,
        }
        if candidate["id"] == source_id:
            direct_matches = correspondences
            continue
        for metric in ranked:
            ranked[metric].append(candidate_scores)

    ranked["match_count"].sort(
        key=lambda item: (-item["match_count"], item["image_id"])
    )
    ranked["normalized_match_count"].sort(
        key=lambda item: (-item["normalized_match_count"], item["image_id"])
    )
    return ranked, direct_matches or []


def _precision_at_five(ranked, relevant_ids):
    return sum(item["image_id"] in relevant_ids for item in ranked[:5]) / 5


def _summarize_variant(per_scene_results):
    metrics = ("match_count", "normalized_match_count")
    summary = {}
    for metric in metrics:
        groups = {"overall": [], "illumination": [], "viewpoint": []}
        for result in per_scene_results:
            score = result["precision_at_5"][metric]
            groups["overall"].append(score)
            groups[result["change_type"]].append(score)
        summary[metric] = {
            group: sum(scores) / len(scores) if scores else 0.0
            for group, scores in groups.items()
        }
    return summary


def _save_visual_examples(original, variants, source_id, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [("Original", original)] + [
        (name.replace("_", " ").title(), image)
        for name, image in variants.items()
    ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for axis, (title, image) in zip(axes.flat, panels):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(f"Part 1 resampling examples: {source_id}")
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def resampling_experiment(
    dataset_root="data/hpatches",
    source_id="v_bricks/1.ppm",
    max_features=500,
    ratio_threshold=0.75,
    visual_output="report/figures/resampling_examples.png",
):
    """Measure same-scene retrieval after Part 1 transforms across 30 scenes."""
    gallery_images = _load_hpatches_images(dataset_root, SELECTED_SCENES)
    gallery = []
    for image in gallery_images:
        with Image.open(image["path"]) as source:
            pixels = np.asarray(source.convert("RGB"))
        image["points"], image["descriptors"] = detect(pixels, max_features)
        gallery.append(image)

    example_source = next((image for image in gallery if image["id"] == source_id), None)
    if example_source is None:
        raise ValueError(
            f"Source image {source_id!r} is not in the selected scene set. "
            f"Choose one of {len(gallery)} gallery image IDs."
        )
    with Image.open(example_source["path"]) as source_file:
        example_original = np.asarray(source_file.convert("RGB"))
    example_variants = _make_variants(example_original)
    visual_path = _save_visual_examples(
        example_original, example_variants, source_id, visual_output
    )

    variants_by_name = {name: [] for name in example_variants}
    scene_queries = [
        image for image in gallery if image["id"].endswith("/1.ppm")
    ]
    for source in scene_queries:
        with Image.open(source["path"]) as source_file:
            original = np.asarray(source_file.convert("RGB"))
        relevant_ids = {
            image["id"] for image in gallery
            if image["scene_id"] == source["scene_id"] and image["id"] != source["id"]
        }
        change_type = (
            "illumination" if source["scene_id"].startswith("i_") else "viewpoint"
        )

        for name, transformed in _make_variants(original).items():
            _, descriptors = detect(transformed, max_features)
            rankings, direct_matches = _rank_transformed_query(
                descriptors, gallery, source["id"], ratio_threshold
            )
            denominator = min(len(descriptors), len(source["descriptors"]))
            variants_by_name[name].append({
                "query_id": source["id"],
                "change_type": change_type,
                "query_keypoints": len(descriptors),
                "matches_to_original": len(direct_matches),
                "match_fraction_to_original": (
                    len(direct_matches) / denominator if denominator else 0.0
                ),
                "mean_match_distance_to_original": (
                    sum(item[2] for item in direct_matches) / len(direct_matches)
                    if direct_matches else None
                ),
                "precision_at_5": {
                    metric: _precision_at_five(ranked, relevant_ids)
                    for metric, ranked in rankings.items()
                },
                "top_5": {
                    metric: ranked[:5] for metric, ranked in rankings.items()
                },
            })

    results = []
    for name, per_scene in variants_by_name.items():
        distances = [
            item["mean_match_distance_to_original"] for item in per_scene
            if item["mean_match_distance_to_original"] is not None
        ]
        results.append({
            "transform": name,
            "mean_query_keypoints": sum(
                item["query_keypoints"] for item in per_scene
            ) / len(per_scene),
            "mean_matches_to_original": sum(
                item["matches_to_original"] for item in per_scene
            ) / len(per_scene),
            "mean_match_fraction_to_original": sum(
                item["match_fraction_to_original"] for item in per_scene
            ) / len(per_scene),
            "mean_match_distance_to_original": (
                sum(distances) / len(distances) if distances else None
            ),
            "precision_at_5": _summarize_variant(per_scene),
            "per_scene": per_scene,
        })

    return {
        "settings": {
            "visual_example_source": source_id,
            "scene_count": len(SELECTED_SCENES),
            "gallery_image_count": len(gallery),
            "resampling_queries": len(scene_queries),
            "relevant_images_per_query": 5,
            "max_features": max_features,
            "ratio_threshold": ratio_threshold,
            "shift": "one pixel right; reflected border",
            "similarities": ["match_count", "normalized_match_count"],
            "rank_tie_break": "image ID ascending",
            "visual_example_file": str(visual_path),
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SIFT retrieval after Part 1 resampling transforms."
    )
    parser.add_argument("dataset_root", nargs="?", default="data/hpatches")
    parser.add_argument("--source", default="v_bricks/1.ppm")
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument(
        "--visual-output", default="report/figures/resampling_examples.png"
    )
    parser.add_argument(
        "--output", default="part2_baseline/results/resampling_results.json"
    )
    args = parser.parse_args()

    result = resampling_experiment(
        args.dataset_root, args.source, args.max_features, args.ratio,
        args.visual_output,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "visual_example_source": result["settings"]["visual_example_source"],
        "max_features": args.max_features,
        "results_file": str(output_path),
        "visual_example_file": result["settings"]["visual_example_file"],
        "results": [
            {
                "transform": item["transform"],
                "mean_matches_to_original": item["mean_matches_to_original"],
                "raw_match_count_precision_at_5": item["precision_at_5"]["match_count"]["overall"],
                "normalized_match_count_precision_at_5": item["precision_at_5"]["normalized_match_count"]["overall"],
            }
            for item in result["results"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
