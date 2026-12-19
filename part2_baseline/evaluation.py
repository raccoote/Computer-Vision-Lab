def evaluate(query_rankings):
    """Compute retrieval metrics overall and by HPatches change type."""
    average_precisions = []
    top1_hits = []
    precision_at_relevant_count = []
    grouped_precision = {"illumination": [], "viewpoint": []}

    for query in query_rankings:
        relevant = set(query["relevant_ids"])
        ranked_ids = query["ranked_ids"]
        if not relevant:
            continue

        cutoff = len(relevant)
        precision_at_relevant_count.append(
            sum(image_id in relevant for image_id in ranked_ids[:cutoff]) / cutoff
        )
        change_type = query.get("change_type")
        if change_type in grouped_precision:
            grouped_precision[change_type].append(precision_at_relevant_count[-1])

        hits = 0
        precision_sum = 0.0
        for rank, image_id in enumerate(ranked_ids, start=1):
            if image_id in relevant:
                hits += 1
                precision_sum += hits / rank

        average_precisions.append(precision_sum / len(relevant))
        top1_hits.append(bool(ranked_ids and ranked_ids[0] in relevant))

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    if not average_precisions:
        return {
            "mean_average_precision": 0.0,
            "top1_accuracy": 0.0,
            "precision_at_relevant_count": 0.0,
            "precision_by_change_type": {
                change_type: 0.0 for change_type in grouped_precision
            },
            "query_count": 0,
        }

    return {
        "mean_average_precision": mean(average_precisions),
        "top1_accuracy": mean(top1_hits),
        "precision_at_relevant_count": mean(precision_at_relevant_count),
        "precision_by_change_type": {
            change_type: mean(values)
            for change_type, values in grouped_precision.items()
        },
        "query_count": len(average_precisions),
    }
