from __future__ import annotations

import math



def evaluate_ranking(
    predictions: dict[int, list[int]],
    ground_truth: dict[int, int],
    k: int = 10,
) -> dict[str, float]:
    users = sorted(set(predictions) & set(ground_truth))
    if not users:
        return {
            f"hit_rate@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            f"mrr@{k}": 0.0,
            "num_eval_users": 0.0,
        }

    hits = []
    precisions = []
    recalls = []
    ndcgs = []
    mrrs = []

    for user_id in users:
        ranked = predictions[user_id][:k]
        truth = ground_truth[user_id]

        if truth in ranked:
            rank = ranked.index(truth) + 1
            hit = 1.0
            precision = 1.0 / k
            recall = 1.0
            ndcg = 1.0 / math.log2(rank + 1)
            mrr = 1.0 / rank
        else:
            hit = 0.0
            precision = 0.0
            recall = 0.0
            ndcg = 0.0
            mrr = 0.0

        hits.append(hit)
        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)
        mrrs.append(mrr)

    return {
        f"hit_rate@{k}": float(sum(hits) / len(hits)),
        f"precision@{k}": float(sum(precisions) / len(precisions)),
        f"recall@{k}": float(sum(recalls) / len(recalls)),
        f"ndcg@{k}": float(sum(ndcgs) / len(ndcgs)),
        f"mrr@{k}": float(sum(mrrs) / len(mrrs)),
        "num_eval_users": float(len(users)),
    }



def candidate_coverage(
    candidates_by_user: dict[int, list[int]],
    ground_truth: dict[int, int],
) -> float:
    users = sorted(set(candidates_by_user) & set(ground_truth))
    if not users:
        return 0.0
    covered = sum(1 for user_id in users if ground_truth[user_id] in candidates_by_user[user_id])
    return float(covered / len(users))



def catalog_coverage(
    predictions: dict[int, list[int]],
    catalog_size: int,
    *,
    k: int,
) -> float:
    if catalog_size <= 0 or not predictions:
        return 0.0
    recommended: set[int] = set()
    for items in predictions.values():
        recommended.update(int(movie_id) for movie_id in items[:k])
    return float(len(recommended) / catalog_size)
