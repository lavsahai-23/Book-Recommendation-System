"""Evaluation metrics (implemented from scratch) and the shared evaluation loop.

Ranking metrics (top-K recommendation):   Precision@K, Recall@K, F1@K, HitRate@K, NDCG@K, Coverage
Rating-prediction metrics:                RMSE, MAE
"""
import time
import numpy as np
import pandas as pd

from src.scoring import MIN_RATING, MAX_RATING

# ---------------------------------------------------------------- ranking metrics (one user)

def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """Fraction of the K recommended books that the user actually liked."""
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """Fraction of the user's liked test books that appear in the top K."""
    return len(set(recommended[:k]) & relevant) / len(relevant) if relevant else 0.0


def f1_at_k(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def hit_rate_at_k(recommended: list, relevant: set, k: int) -> float:
    """1 if at least one liked book is in the top K, otherwise 0."""
    return float(len(set(recommended[:k]) & relevant) > 0)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance: hits near the top count more."""
    gains = [1.0 / np.log2(rank + 2) for rank, isbn in enumerate(recommended[:k]) if isbn in relevant]
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return sum(gains) / ideal if ideal > 0 else 0.0


def catalog_coverage(all_recommended: set, n_catalog_items: int) -> float:
    """Share of the catalogue that appears in at least one user's recommendations."""
    return len(all_recommended) / n_catalog_items


# ---------------------------------------------------------------- rating-prediction metrics

def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error: large mistakes are punished more."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error: the average size of a mistake."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


# ---------------------------------------------------------------- shared evaluation loop

def select_eval_users(train: pd.DataFrame, test: pd.DataFrame, threshold: float = 7,
                      max_users: int = 2000, seed: int = 42) -> list:
    """Same users for EVERY model: users with >=1 relevant test book, randomly sampled with a fixed seed."""
    relevant_users = test.loc[test["Book-Rating"] >= threshold, "User-ID"].unique()
    relevant_users = np.intersect1d(relevant_users, train["User-ID"].unique())
    rng = np.random.default_rng(seed)
    if len(relevant_users) > max_users:
        relevant_users = rng.choice(relevant_users, size=max_users, replace=False)
    return sorted(relevant_users.tolist())


def top_k_items(model, scores: np.ndarray, rows: np.ndarray, popularity: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the K best UNSEEN books per user (popularity breaks ties)."""
    ranked = scores.astype(np.float64) + 1e-9 * popularity           # tiny tie-breaker
    seen = model.seen[rows].tocoo()
    ranked[seen.row, seen.col] = -np.inf                             # never recommend a book the user already rated
    top = np.argpartition(-ranked, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(ranked, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


def evaluate_model(model, name: str, train: pd.DataFrame, test: pd.DataFrame, popularity: np.ndarray,
                   eval_users: list, k: int = 10, threshold: float = 7, batch_size: int = 250):
    """Run ranking + rating metrics for one model on the given users. Returns (summary dict, per-user table)."""
    relevant = test[test["Book-Rating"] >= threshold].groupby("User-ID")["ISBN"].apply(set).to_dict()
    n_train = train.groupby("User-ID").size()
    test_by_user = {u: g for u, g in test[test["User-ID"].isin(eval_users)].groupby("User-ID")}

    per_user, all_recs, actual, predicted, informed = [], set(), [], [], []
    start = time.time()
    for i in range(0, len(eval_users), batch_size):
        users = eval_users[i:i + batch_size]
        batch = model.score_batch(users)
        top = top_k_items(model, batch.rank, batch.rows, popularity, k)
        for j, user in enumerate(users):
            recs = model.items[top[j]].tolist()
            all_recs.update(recs)
            rel = relevant.get(user, set())
            p, r = precision_at_k(recs, rel, k), recall_at_k(recs, rel, k)
            per_user.append({"User-ID": user, "n_train": int(n_train[user]), "precision": p, "recall": r,
                             "f1": f1_at_k(p, r), "hit": hit_rate_at_k(recs, rel, k), "ndcg": ndcg_at_k(recs, rel, k)})
            # rating prediction on ALL of this user's test ratings
            rows_u = test_by_user[user]
            cols = model.items.get_indexer(rows_u["ISBN"])
            pred = batch.pred[j, cols].astype(np.float64)
            has_info = ~np.isnan(pred)
            pred = np.where(has_info, pred, popularity[cols])         # fall back to the popularity estimate
            actual.extend(rows_u["Book-Rating"].tolist())
            predicted.extend(np.clip(pred, MIN_RATING, MAX_RATING).tolist())
            informed.extend(has_info.tolist())
    seconds = time.time() - start
    informed_mask = np.array(informed, dtype=bool)

    table = pd.DataFrame(per_user)
    summary = {
        "Model": name, f"Precision@{k}": table["precision"].mean(), f"Recall@{k}": table["recall"].mean(),
        f"F1@{k}": table["f1"].mean(), f"HitRate@{k}": table["hit"].mean(), f"NDCG@{k}": table["ndcg"].mean(),
        "Coverage": catalog_coverage(all_recs, len(model.items)),
        "RMSE": rmse(actual, predicted), "MAE": mae(actual, predicted),
        "PredictionCoverage": float(np.mean(informed)),
        "RMSE_informed_only": (rmse(np.array(actual)[informed_mask], np.array(predicted)[informed_mask])
                               if informed_mask.any() else float("nan")),
        "EvalSeconds": seconds, "UsersEvaluated": len(eval_users), "TestRatingsScored": len(actual),
    }
    return summary, table
