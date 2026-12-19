import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from part2_baseline.dataset import _find_sequence_root


def _set_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "#f6f4ee",
        "axes.facecolor": "#fffdf8",
        "axes.edgecolor": "#c9c4b8",
        "axes.labelcolor": "#293233",
        "text.color": "#293233",
        "xtick.color": "#485353",
        "ytick.color": "#485353",
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _rank_curve(queries, cutoffs):
    precision = []
    recall = []
    for cutoff in cutoffs:
        query_precisions = []
        query_recalls = []
        for query in queries:
            scene_id = query["query_id"].split("/", 1)[0]
            ranked = query["ranked"][:cutoff]
            hits = sum(item["image_id"].startswith(scene_id + "/") for item in ranked)
            query_precisions.append(hits / cutoff)
            query_recalls.append(hits / 5)
        precision.append(float(np.mean(query_precisions)))
        recall.append(float(np.mean(query_recalls)))
    return precision, recall


def _plot_rank_quality(results, output_dir):
    cutoffs = np.arange(1, 21)
    methods = [("Part 2", results["part2_baseline"]["queries"], "#293233", "--", 2.8)]
    palette = plt.cm.viridis(np.linspace(0.08, 0.88, len(results["vocabulary_results"])))
    methods.extend(
        (f"BoVW k={item['vocabulary_size']}", item["queries"], color, "-", 1.8)
        for item, color in zip(results["vocabulary_results"], palette)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for label, queries, color, linestyle, linewidth in methods:
        precision, recall = _rank_curve(queries, cutoffs)
        axes[0].plot(cutoffs, precision, color=color, linestyle=linestyle,
                     linewidth=linewidth, label=label)
        axes[1].plot(cutoffs, recall, color=color, linestyle=linestyle,
                     linewidth=linewidth, label=label)
    axes[0].set_title("Mean Precision@K", loc="left", weight="bold")
    axes[0].set_ylabel("Precision")
    axes[1].set_title("Mean Recall@K", loc="left", weight="bold")
    axes[1].set_ylabel("Recall")
    for ax in axes:
        ax.set_xlabel("Rank cutoff K")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Ranking quality across the first 20 results", x=0.02,
                 ha="left", fontsize=14, weight="bold")
    path = output_dir / "ranking_quality_by_k.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_change_type(results, output_dir):
    vocabularies = results["vocabulary_results"]
    sizes = [item["vocabulary_size"] for item in vocabularies]
    baseline = results["part2_baseline"]["metrics"]["precision_by_change_type"]
    palette = {"illumination": "#d57738", "viewpoint": "#007f73"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, change_type in zip(axes, ("illumination", "viewpoint")):
        values = [item["metrics"]["precision_by_change_type"][change_type]
                  for item in vocabularies]
        ax.plot(sizes, values, "o-", color=palette[change_type], linewidth=2.5,
                markersize=7, label="TF-IDF BoVW")
        ax.axhline(baseline[change_type], color="#293233", linestyle="--",
                   linewidth=1.8, label="Part 2")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, labels=[str(value) for value in sizes])
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Vocabulary size")
        ax.set_ylabel("Precision@5")
        ax.set_title(change_type.title() + " queries", loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    fig.suptitle("Retrieval accuracy by image change type", x=0.02,
                 ha="left", fontsize=14, weight="bold")
    path = output_dir / "precision_by_change_type.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_retrieval_examples(results, output_dir, dataset_root):
    vocabulary = results["vocabulary_results"][-1]
    ranked_queries = []
    for query in vocabulary["queries"]:
        scene_id = query["query_id"].split("/", 1)[0]
        hits = sum(item["image_id"].startswith(scene_id + "/")
                   for item in query["ranked"][:5])
        ranked_queries.append((hits, query["query_id"], query))
    best = min(ranked_queries, key=lambda item: (-item[0], item[1]))
    hardest = min(ranked_queries, key=lambda item: (item[0], item[1]))
    examples = [best]
    if hardest[1] != best[1]:
        examples.append(hardest)

    image_root = _find_sequence_root(dataset_root)
    if image_root is None:
        raise FileNotFoundError(f"No HPatches sequence folders found under {dataset_root}")
    fig, axes = plt.subplots(len(examples), 6, figsize=(16, 3.2 * len(examples)),
                             squeeze=False, constrained_layout=True)
    for row_index, (hits, query_id, query) in enumerate(examples):
        scene_id = query_id.split("/", 1)[0]
        displayed = [(query_id, "Query", None), *[
            (item["image_id"], f"Rank {rank}", item)
            for rank, item in enumerate(query["ranked"][:5], start=1)
        ]]
        for ax, (image_id, label, ranking) in zip(axes[row_index], displayed):
            image_path = image_root / image_id
            with Image.open(image_path) as source:
                ax.imshow(source.convert("RGB"))
            ax.set_title(f"{label}\n{image_id}", fontsize=8)
            ax.axis("off")
            if ranking is None:
                border = "#d9a441"
            else:
                border = "#16856f" if image_id.startswith(scene_id + "/") else "#cf5c4b"
            ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=border,
                                   linewidth=3, transform=ax.transAxes, clip_on=False))
        quality = "best" if row_index == 0 else "hardest"
        axes[row_index, 0].set_ylabel(
            f"{quality.title()} query\n{hits}/5 relevant in top five",
            fontsize=9, weight="bold",
        )
    fig.suptitle(
        f"Actual HPatches retrieval examples | vocabulary {vocabulary['vocabulary_size']}\n"
        "Green: same-scene relevant | red: distractor | gold: query",
        x=0.02, ha="left", fontsize=13, weight="bold",
    )
    path = output_dir / "retrieval_examples.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def create_figures(results_path, output_dir, dataset_root="data/hpatches"):
    results_path = Path(results_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    vocabulary_results = results["vocabulary_results"]
    vocabulary_sizes = [item["vocabulary_size"] for item in vocabulary_results]
    baseline = results["part2_baseline"]
    baseline_metrics = baseline["metrics"]

    _set_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    precision = [item["metrics"]["precision_at_relevant_count"] for item in vocabulary_results]
    mean_ap = [item["metrics"]["mean_average_precision"] for item in vocabulary_results]
    axes[0].plot(vocabulary_sizes, precision, "o-", color="#007f73", linewidth=2.5,
                 markersize=7, label="Precision@5")
    axes[0].plot(vocabulary_sizes, mean_ap, "s-", color="#e17940", linewidth=2.5,
                 markersize=6, label="Mean AP")
    axes[0].axhline(baseline_metrics["precision_at_relevant_count"], color="#007f73",
                    linestyle="--", alpha=0.65, label="Part 2 Precision@5")
    axes[0].axhline(baseline_metrics["mean_average_precision"], color="#e17940",
                    linestyle=":", alpha=0.75, label="Part 2 Mean AP")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(vocabulary_sizes, labels=[str(value) for value in vocabulary_sizes])
    axes[0].set_ylim(0, 1.03)
    axes[0].set_xlabel("Visual vocabulary size (words)")
    axes[0].set_ylabel("Retrieval score")
    axes[0].set_title("Accuracy vs. vocabulary size", loc="left", weight="bold")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)

    bovw_times = [item["timing"]["bovw_total_seconds"] for item in vocabulary_results]
    fit_times = [item["timing"]["kmeans_fit_seconds"] for item in vocabulary_results]
    ranking_times = [item["timing"]["encoding_and_ranking_seconds"]
                     for item in vocabulary_results]
    axes[1].bar(vocabulary_sizes, fit_times, width=0.68, color="#e5a24b",
                label="K-means fit")
    axes[1].bar(vocabulary_sizes, ranking_times, width=0.68, bottom=fit_times,
                color="#007f73", label="Encoding + ranking")
    axes[1].axhline(baseline["timing_seconds"], color="#b54b3a", linestyle="--",
                    linewidth=2, label="Part 2 pairwise matching")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(vocabulary_sizes, labels=[str(value) for value in vocabulary_sizes])
    axes[1].set_xlabel("Visual vocabulary size (words)")
    axes[1].set_ylabel("Seconds (lower is faster)")
    axes[1].set_title("Computation time", loc="left", weight="bold")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("HPatches fixed-scene retrieval | Part 2 vs. TF-IDF BoVW",
                 x=0.02, ha="left", fontsize=14, weight="bold")
    chart_path = output_dir / "accuracy_and_computation.png"
    fig.savefig(chart_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    speedups = [baseline["timing_seconds"] / duration if duration else 0
                for duration in bovw_times]
    bars = ax.bar([str(value) for value in vocabulary_sizes], speedups,
                  color=["#007f73" if value >= 1 else "#cf7651" for value in speedups])
    ax.axhline(1, color="#293233", linestyle="--", linewidth=1.5,
               label="Same time as Part 2")
    ax.set_xlabel("Visual vocabulary size (words)")
    ax.set_ylabel("Part 2 time / BoVW time (x)")
    ax.set_title("BoVW speedup after shared feature extraction", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}x",
                ha="center", va="bottom", fontsize=9)
    ax.legend(frameon=False)
    speedup_path = output_dir / "bovw_speedup.png"
    fig.savefig(speedup_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    accuracy_fig, accuracy_axes = plt.subplots(1, 2, figsize=(11, 4.6),
                                                constrained_layout=True)
    accuracy_axes[0].plot(vocabulary_sizes, precision, "o-", color="#007f73",
                          linewidth=2.5, markersize=7, label="BoVW")
    accuracy_axes[0].axhline(baseline_metrics["precision_at_relevant_count"],
                             color="#293233", linestyle="--", label="Part 2")
    accuracy_axes[0].set_title("Precision@5", loc="left", weight="bold")
    accuracy_axes[0].set_ylabel("Score")
    accuracy_axes[0].legend(frameon=False)
    accuracy_axes[1].plot(vocabulary_sizes, mean_ap, "s-", color="#e17940",
                          linewidth=2.5, markersize=6, label="BoVW")
    accuracy_axes[1].axhline(baseline_metrics["mean_average_precision"],
                             color="#293233", linestyle="--", label="Part 2")
    accuracy_axes[1].set_title("Mean average precision", loc="left", weight="bold")
    accuracy_axes[1].legend(frameon=False)
    for ax in accuracy_axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(vocabulary_sizes, labels=[str(value) for value in vocabulary_sizes])
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Vocabulary size")
        ax.grid(axis="y", alpha=0.22)
    accuracy_fig.suptitle("BoVW retrieval accuracy by vocabulary size", x=0.02,
                          ha="left", fontsize=14, weight="bold")
    accuracy_path = output_dir / "accuracy_by_vocabulary.png"
    accuracy_fig.savefig(accuracy_path, dpi=180, bbox_inches="tight")
    plt.close(accuracy_fig)

    change_type_path = _plot_change_type(results, output_dir)
    ranking_path = _plot_rank_quality(results, output_dir)
    examples_path = _plot_retrieval_examples(results, output_dir, dataset_root)
    return [chart_path, accuracy_path, change_type_path, ranking_path,
            speedup_path, examples_path]


def main():
    parser = argparse.ArgumentParser(description="Plot Part 3 BoVW retrieval results.")
    parser.add_argument("--results", default="part3_bovw/results/bovw_retrieval.json")
    parser.add_argument("--output-dir", default="part3_bovw/results/figures")
    parser.add_argument("--dataset-root", default="data/hpatches")
    args = parser.parse_args()
    for path in create_figures(args.results, args.output_dir, args.dataset_root):
        print(path)


if __name__ == "__main__":
    main()