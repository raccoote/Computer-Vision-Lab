import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from part2_baseline.detector import _get_cv2, detect
from part2_baseline.dataset import _find_sequence_root, download_hpatches
from part2_baseline.evaluation import evaluate
from part2_baseline.matcher import match


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm"}
EXTENSION_PRIORITY = {".ppm": 0, ".png": 1, ".jpg": 2, ".jpeg": 3, ".bmp": 4}
SELECTED_SCENES = (
    "i_ajuntament", "i_bologna", "i_books", "i_boutique", "i_brooklyn",
    "i_castle", "i_chestnuts", "i_fruits", "i_greenhouse", "i_lionday",
    "i_nescafe", "i_school", "i_ski", "i_village", "i_zion",
    "v_abstract", "v_bark", "v_bird", "v_boat", "v_bricks",
    "v_busstop", "v_circus", "v_graffiti", "v_laptop", "v_london",
    "v_posters", "v_soldiers", "v_tabletop", "v_war", "v_yard",
)


def _load_hpatches_images(dataset_root, scene_ids=SELECTED_SCENES):
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"HPatches dataset directory not found: {dataset_root}")

    if not any(
        path.is_dir() and path.name.startswith(("i_", "v_"))
        for path in dataset_root.iterdir()
    ):
        nested_root = _find_sequence_root(dataset_root)
        if nested_root is not None:
            dataset_root = nested_root

    selected = set(scene_ids) if scene_ids is not None else None
    images = []
    for sequence_dir in sorted(dataset_root.iterdir()):
        if not sequence_dir.is_dir() or not sequence_dir.name.startswith(("i_", "v_")):
            continue
        if selected is not None and sequence_dir.name not in selected:
            continue
        for image_number in range(1, 7):
            candidates = [
                path for path in sequence_dir.glob(f"{image_number}.*")
                if path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if not candidates:
                continue
            image_path = min(
                candidates,
                key=lambda path: EXTENSION_PRIORITY[path.suffix.lower()],
            )
            images.append({
                "id": image_path.relative_to(dataset_root).as_posix(),
                "scene_id": sequence_dir.name,
                "path": image_path,
            })

    found_scenes = {image["scene_id"] for image in images}
    if selected is not None:
        missing_scenes = sorted(selected - found_scenes)
        if missing_scenes:
            raise ValueError(
                "Selected HPatches scenes missing from dataset: "
                + ", ".join(missing_scenes)
            )
        incomplete = sorted(
            scene for scene in selected
            if sum(image["scene_id"] == scene for image in images) != 6
        )
        if incomplete:
            raise ValueError(
                "Expected six images in each selected scene; incomplete scenes: "
                + ", ".join(incomplete)
            )
    if not images:
        raise ValueError(
            f"No images found in HPatches sequences under {dataset_root}; "
            "expected i_* or v_* folders containing image files."
        )
    return images


def retrieve(
    dataset_root="data/hpatches",
    max_features=500,
    ratio_threshold=0.75,
    scene_ids=SELECTED_SCENES,
):
    """Run fixed-scene HPatches retrieval with three similarity definitions."""
    images = _load_hpatches_images(dataset_root, scene_ids)
    for image in images:
        with Image.open(image["path"]) as source:
            image_array = np.asarray(source.convert("RGB"))
        image["points"], image["descriptors"] = detect(image_array, max_features)

    ranking_inputs = {
        "match_count": [],
        "normalized_match_count": [],
        "mean_match_distance": [],
    }
    results = []
    for query in images:
        candidate_scores = []
        for candidate in images:
            if candidate["id"] == query["id"]:
                continue
            correspondences = match(
                query["descriptors"], candidate["descriptors"], ratio_threshold
            )
            denominator = min(len(query["descriptors"]), len(candidate["descriptors"]))
            match_count = len(correspondences)
            normalized_count = match_count / denominator if denominator else 0.0
            mean_distance = (
                sum(item[2] for item in correspondences) / match_count
                if match_count else None
            )
            candidate_scores.append({
                "image_id": candidate["id"],
                "match_count": match_count,
                "normalized_match_count": normalized_count,
                "mean_match_distance": mean_distance,
            })

        relevant_ids = {
            image["id"] for image in images
            if image["scene_id"] == query["scene_id"] and image["id"] != query["id"]
        }
        change_type = "illumination" if query["scene_id"].startswith("i_") else "viewpoint"
        for metric, sort_key in (
            ("match_count", lambda item: (-item["match_count"], item["image_id"])),
            ("normalized_match_count", lambda item: (
                -item["normalized_match_count"], item["image_id"]
            )),
            ("mean_match_distance", lambda item: (
                item["mean_match_distance"] is None,
                item["mean_match_distance"] if item["mean_match_distance"] is not None else 0,
                item["image_id"],
            )),
        ):
            ranked_ids = [
                item["image_id"] for item in sorted(candidate_scores, key=sort_key)
            ]
            ranking_inputs[metric].append({
                "relevant_ids": relevant_ids,
                "ranked_ids": ranked_ids,
                "change_type": change_type,
            })

        ranked = sorted(candidate_scores, key=lambda item: (
            -item["match_count"], item["image_id"]
        ))
        results.append({
            "query_id": query["id"],
            "change_type": change_type,
            "ranked": ranked,
        })

    metrics = {metric: evaluate(rankings) for metric, rankings in ranking_inputs.items()}
    return {
        "settings": {
            "scene_ids": sorted({image["scene_id"] for image in images}),
            "scene_count": len({image["scene_id"] for image in images}),
            "image_count": len(images),
            "max_features": max_features,
            "ratio_threshold": ratio_threshold,
            "relevant_images_per_query": 5,
            "primary_metric": "match_count",
        },
        "metrics": metrics,
        "queries": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run SIFT retrieval on HPatches sequences.")
    parser.add_argument("dataset_root", nargs="?", default="data/hpatches")
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument(
        "--download", action="store_true",
        help="download the approximately 1.3 GB HPatches full-sequences archive first",
    )
    parser.add_argument(
        "--output", default="part2_baseline/results/retrieval_results.json",
        help="path for full JSON rankings (default: %(default)s)",
    )
    args = parser.parse_args()

    try:
        _get_cv2()
    except RuntimeError as error:
        parser.error(str(error))

    dataset_root = download_hpatches(args.dataset_root) if args.download else args.dataset_root
    result = retrieve(dataset_root, args.max_features, args.ratio)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "metrics": result["metrics"],
        "query_count": len(result["queries"]),
        "max_features": args.max_features,
        "ratio_threshold": args.ratio,
        "results_file": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
