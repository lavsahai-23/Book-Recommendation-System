"""EDA and results figures (Matplotlib + Seaborn). Every function saves a PNG and closes the figure."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / name, dpi=130)
    plt.close(fig)


def _loglog_distribution(counts: pd.Series, ax, title: str, xlabel: str, ylabel: str) -> None:
    dist = counts.value_counts().sort_index()
    ax.scatter(dist.index, dist.values, s=10)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def make_eda_figures(books_raw: pd.DataFrame, ratings_raw: pd.DataFrame, books: pd.DataFrame,
                     ratings: pd.DataFrame, out_dir: Path) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit = ratings[ratings["is_explicit"]]
    merged = ratings.merge(books[["ISBN", "Book-Title", "Book-Author"]], on="ISBN")

    # 1. rating distribution (all vs explicit)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(x="Book-Rating", data=ratings, ax=ax[0], color="#4c72b0"); ax[0].set_title("All interactions (0 = implicit)")
    sns.countplot(x="Book-Rating", data=explicit, ax=ax[1], color="#4c72b0"); ax[1].set_title("Explicit ratings only (1-10)")
    _save(fig, out_dir, "01_rating_distribution.png")

    # 2. most popular books (by number of ratings)
    fig, ax = plt.subplots(figsize=(9, 5))
    merged.groupby("Book-Title").size().nlargest(10).sort_values().plot.barh(ax=ax, color="#55a868")
    ax.set_title("10 most rated books"); ax.set_xlabel("Number of interactions")
    _save(fig, out_dir, "02_most_popular_books.png")

    # 3. most active users
    fig, ax = plt.subplots(figsize=(9, 4))
    ratings.groupby("User-ID").size().nlargest(10).plot.bar(ax=ax, color="#c44e52")
    ax.set_title("10 most active users"); ax.set_ylabel("Number of interactions")
    _save(fig, out_dir, "03_most_active_users.png")

    # 4. most frequently rated authors
    fig, ax = plt.subplots(figsize=(9, 5))
    merged.groupby("Book-Author").size().nlargest(10).sort_values().plot.barh(ax=ax, color="#8172b2")
    ax.set_title("10 most rated authors"); ax.set_xlabel("Number of interactions")
    _save(fig, out_dir, "04_most_rated_authors.png")

    # 5. publication year distribution (valid years only)
    fig, ax = plt.subplots(figsize=(9, 4))
    years = books["Year-Of-Publication"].dropna()
    sns.histplot(years, bins=range(1900, 2008, 2), ax=ax, color="#4c72b0")
    ax.set_title("Publication year (1900-2006, invalid years removed)")
    _save(fig, out_dir, "05_publication_year.png")

    # 6 + 7. user and book interaction distributions
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    _loglog_distribution(ratings.groupby("User-ID").size(), ax[0], "Interactions per user", "Interactions by a user", "Number of users")
    _loglog_distribution(ratings.groupby("ISBN").size(), ax[1], "Interactions per book", "Interactions with a book", "Number of books")
    _save(fig, out_dir, "06_07_interaction_distributions.png")

    # 8. explicit vs implicit
    fig, ax = plt.subplots(figsize=(5, 5))
    counts = ratings["is_explicit"].value_counts().rename({True: "Explicit (1-10)", False: "Implicit (0)"})
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", colors=["#dd8452", "#4c72b0"][: len(counts)])
    ax.set_title("Explicit vs implicit feedback")
    _save(fig, out_dir, "08_explicit_vs_implicit.png")

    # 9. sparsity
    def sparsity(df):
        return 1 - len(df) / (df["User-ID"].nunique() * df["ISBN"].nunique())
    fig, ax = plt.subplots(figsize=(6, 4))
    values = {"All interactions": sparsity(ratings), "Explicit only": sparsity(explicit)}
    ax.bar(list(values), [v * 100 for v in values.values()], color=["#4c72b0", "#dd8452"])
    ax.set_ylim(99.9, 100.0); ax.set_ylabel("Empty cells in user x book matrix (%)")
    for i, v in enumerate(values.values()):
        ax.text(i, v * 100, f"{v:.4%}", ha="center", va="bottom")
    ax.set_title("Data sparsity")
    _save(fig, out_dir, "09_sparsity.png")
    return sorted(p.name for p in out_dir.glob("*.png"))


def plot_model_comparison(results: pd.DataFrame, out_dir: Path, k: int = 10) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = [f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}", f"HitRate@{k}"]
    fig, ax = plt.subplots(figsize=(10, 5))
    results.set_index("Model")[metrics].plot.bar(ax=ax, rot=20)
    ax.set_title(f"Ranking quality @ {k} (same users, same test data)"); ax.set_ylabel("Score")
    _save(fig, out_dir, "10_model_comparison_ranking.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    results.set_index("Model")[["RMSE", "MAE"]].plot.bar(ax=ax, rot=20)
    ax.set_title("Rating prediction error (lower is better)")
    _save(fig, out_dir, "11_model_comparison_errors.png")
