"""Run the whole experiment: preprocess -> split -> train 5 models -> evaluate -> save results + figures.

Usage:  python main.py            (full run)
        python main.py --skip-eda (skip the EDA figures)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_all, load_processed, PROCESSED_DIR
from src.preprocessing import clean_books, clean_users, clean_ratings, filter_active, user_wise_split
from src.popularity_model import PopularityModel
from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.content_based import ContentBasedModel
from src.hybrid_model import HybridModel
from src.evaluation import select_eval_users, evaluate_model
from src.visualization import make_eda_figures, plot_model_comparison

SEED, K, RELEVANCE_THRESHOLD = 42, 10, 7
MIN_USER_RATINGS, MIN_BOOK_RATINGS = 3, 2
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def preprocess_and_split(skip_eda: bool) -> dict:
    """Clean the raw files, filter, split, and save the processed tables. Raw CSVs are never changed."""
    books_raw, users_raw, ratings_raw = load_all()
    books, users = clean_books(books_raw), clean_users(users_raw)
    ratings = clean_ratings(ratings_raw, books, users)
    explicit = ratings[ratings["is_explicit"]]
    filtered = filter_active(explicit, MIN_USER_RATINGS, MIN_BOOK_RATINGS)
    train, test, dropped = user_wise_split(filtered, test_fraction=0.2, seed=SEED)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    books.to_csv(PROCESSED_DIR / "books_clean.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train_explicit.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test_explicit.csv", index=False)

    if not skip_eda:
        make_eda_figures(books_raw, ratings_raw, books, ratings, RESULTS_DIR / "visualizations")

    stats = {
        "raw_books": len(books_raw), "raw_users": len(users_raw), "raw_ratings": len(ratings_raw),
        "clean_books": len(books), "ratings_after_cleaning": len(ratings),
        "explicit_ratings": int(ratings["is_explicit"].sum()), "implicit_interactions": int((~ratings["is_explicit"]).sum()),
        "filtered_ratings": len(filtered), "filtered_users": filtered["User-ID"].nunique(),
        "filtered_books": filtered["ISBN"].nunique(), "train_rows": len(train), "test_rows": len(test),
        "test_rows_dropped_unseen_book": dropped,
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-eda", action="store_true")
    parser.add_argument("--max-users", type=int, default=0, help="0 = evaluate every eligible user")
    args = parser.parse_args()

    t0 = time.time()
    print("1/4 Preprocessing and splitting ...")
    stats = preprocess_and_split(args.skip_eda)
    pd.Series(stats).to_csv(RESULTS_DIR / "dataset_statistics.csv", header=["value"])

    books, train, test = load_processed()
    eval_users = select_eval_users(train, test, RELEVANCE_THRESHOLD,
                                   max_users=args.max_users or 10**9, seed=SEED)
    print(f"   evaluation users: {len(eval_users)} (relevant = test rating >= {RELEVANCE_THRESHOLD}, K = {K})")

    print("2/4 Training models ...")
    fit_seconds = {}
    def timed(name, build):
        start = time.time(); model = build(); fit_seconds[name] = time.time() - start; return model
    popularity = timed("Popularity", lambda: PopularityModel(min_votes=10).fit(train))
    user_cf = timed("User-based CF", lambda: UserBasedCF(k=50).fit(train))
    item_cf = timed("Item-based CF", lambda: ItemBasedCF(k=50).fit(train))
    content = timed("Content-based", lambda: ContentBasedModel().fit(train, books))
    hybrid = HybridModel(item_cf, content, weight_cf=0.5)
    fit_seconds["Hybrid (0.5 CF + 0.5 content)"] = fit_seconds["Item-based CF"] + fit_seconds["Content-based"]

    print("3/4 Evaluating ...")
    pop_scores = popularity.item_scores.astype(np.float64)
    models = {"Popularity": popularity, "User-based CF": user_cf, "Item-based CF": item_cf,
              "Content-based": content, "Hybrid (0.5 CF + 0.5 content)": hybrid}
    rows, per_user = [], {}
    for name, model in models.items():
        summary, table = evaluate_model(model, name, train, test, pop_scores, eval_users, k=K, threshold=RELEVANCE_THRESHOLD)
        summary["FitSeconds"] = fit_seconds[name]
        summary["MillisecondsPerUser"] = 1000 * summary["EvalSeconds"] / len(eval_users)
        rows.append(summary); per_user[name] = table
        print(f"   {name:32s} P@{K}={summary[f'Precision@{K}']:.4f}  NDCG@{K}={summary[f'NDCG@{K}']:.4f}  RMSE={summary['RMSE']:.3f}")
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Sensitivity of the hybrid to its weight (reported, NOT used to pick the headline result)
    sens = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        s, _ = evaluate_model(HybridModel(item_cf, content, weight_cf=w), f"w_cf={w}", train, test, pop_scores, eval_users, k=K, threshold=RELEVANCE_THRESHOLD)
        sens.append({"CF weight": w, f"Precision@{K}": s[f"Precision@{K}"], f"Recall@{K}": s[f"Recall@{K}"],
                     f"NDCG@{K}": s[f"NDCG@{K}"], f"HitRate@{K}": s[f"HitRate@{K}"], "RMSE": s["RMSE"]})
    pd.DataFrame(sens).to_csv(RESULTS_DIR / "hybrid_weight_sensitivity.csv", index=False)

    # Cold-start view: ranking quality by how many TRAIN ratings the user has
    cold = []
    bins = [(0, 3, "2-3 train ratings"), (3, 9, "4-9"), (9, 10**9, "10+")]
    for name, table in per_user.items():
        for low, high, label in bins:
            part = table[(table["n_train"] > low) & (table["n_train"] <= high)]
            cold.append({"Model": name, "UserGroup": label, "Users": len(part),
                         f"HitRate@{K}": part["hit"].mean(), f"NDCG@{K}": part["ndcg"].mean()})
    pd.DataFrame(cold).to_csv(RESULTS_DIR / "cold_start_by_user_activity.csv", index=False)

    print("4/4 Saving figures ...")
    plot_model_comparison(results, RESULTS_DIR / "visualizations", K)
    print(f"Done in {time.time() - t0:.0f}s. Results are in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
