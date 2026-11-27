"""Simple Streamlit demo.  Run from the project root:   streamlit run app/streamlit_app.py

Requires `python main.py` to have been run once (it creates dataset/processed/*.csv).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_processed
from src.popularity_model import PopularityModel
from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.content_based import ContentBasedModel
from src.hybrid_model import HybridModel, similar_books_hybrid
from src.evaluation import top_k_items

MODEL_NAMES = ["Popularity", "User-based CF", "Item-based CF", "Content-based", "Hybrid (CF + content)"]

st.set_page_config(page_title="Book Recommender", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Training the models (first start takes about a minute)...")
def load_everything():
    books, train, _ = load_processed()
    books = books.drop_duplicates("ISBN").set_index("ISBN")
    popularity = PopularityModel(min_votes=10).fit(train)
    user_cf = UserBasedCF(k=50).fit(train)
    item_cf = ItemBasedCF(k=50).fit(train)
    content = ContentBasedModel().fit(train, books.reset_index())
    hybrid = HybridModel(item_cf, content, weight_cf=0.5)
    models = {"Popularity": popularity, "User-based CF": user_cf, "Item-based CF": item_cf,
              "Content-based": content, "Hybrid (CF + content)": hybrid}
    return books, train, models, item_cf, content


def show_books(isbns, books, extra: pd.Series = None):
    """Table with title, author and publication year."""
    table = books.reindex(list(isbns))[["Book-Title", "Book-Author", "Year-Of-Publication"]].copy()
    table["Year-Of-Publication"] = table["Year-Of-Publication"].map(lambda y: "unknown" if pd.isna(y) else int(y))
    if extra is not None:
        table["score"] = np.round(np.asarray(extra, dtype=float), 3)
    table.columns = ["Title", "Author", "Year"] + (["Score"] if extra is not None else [])
    table.index = range(1, len(table) + 1)
    st.table(table)


try:
    books, train, models, item_cf, content = load_everything()
except FileNotFoundError:
    st.error("Processed data not found. Run `python main.py` once from the project root, then restart this app.")
    st.stop()

popularity_scores = models["Popularity"].item_scores.astype(np.float64)

st.title("📚 Book Recommendation System")
model_name = st.sidebar.selectbox("Recommendation model", MODEL_NAMES, index=4)
top_n = st.sidebar.slider("Number of recommendations", 5, 20, 10)
st.sidebar.caption("Trained on explicit ratings only (1-10). Dataset ends around 2004, so no recent books.")

tab_pop, tab_search, tab_user = st.tabs(["Popular books", "Search & similar books", "Recommend for a user"])

# ---------------------------------------------------------------- popular books
with tab_pop:
    st.subheader("Most popular books (Bayesian weighted rating)")
    stats = models["Popularity"].book_stats.head(top_n)
    show_books(stats.index, books, stats["weighted_rating"])
    st.caption("Weighted rating = book average pulled towards the global average when a book has few ratings.")

# ---------------------------------------------------------------- search + similar
with tab_search:
    st.subheader("Search a book by title")
    query = st.text_input("Title contains", value="harry potter")
    in_model = books.loc[books.index.isin(content.items)]
    matches = in_model[in_model["Book-Title"].str.contains(query, case=False, na=False, regex=False)].head(50) if query else in_model.head(0)
    if matches.empty:
        st.info("No matching book that has ratings in the training data. Try another word.")
    else:
        labels = {isbn: f"{row['Book-Title']} - {row['Book-Author']}" for isbn, row in matches.iterrows()}
        chosen = st.selectbox("Select a book", list(labels), format_func=labels.get)
        info = books.loc[chosen]
        left, right = st.columns([1, 3])
        with right:
            st.markdown(f"**{info['Book-Title']}**  \nAuthor: {info['Book-Author']}  \n"
                        f"Year: {'unknown' if pd.isna(info['Year-Of-Publication']) else int(info['Year-Of-Publication'])}  \n"
                        f"Publisher: {info['Publisher']}  \nISBN: {chosen}")
        with left:
            url = info.get("Image-URL-M")
            if isinstance(url, str) and url.startswith("http"):
                st.image(url, width=110)

        st.markdown(f"### Books similar to this one ({model_name})")
        if model_name == "Popularity":
            st.info("The popularity model has no notion of similarity. Showing the most popular books instead.")
            s = models["Popularity"].book_stats.drop(index=chosen, errors="ignore").head(top_n)
            show_books(s.index, books, s["weighted_rating"])
        elif model_name in ("Item-based CF", "User-based CF"):
            if model_name == "User-based CF":
                st.info("User-based CF compares users, not books. Showing item-based CF similarity instead.")
            sim = item_cf.similar_books(chosen, top_n)
            show_books(sim["ISBN"], books, sim["similarity"])
        elif model_name == "Content-based":
            sim = content.similar_books(chosen, top_n)
            show_books(sim.index, books, sim["similarity"])
        else:
            top, score = similar_books_hybrid(item_cf, content, chosen, top_n, weight_cf=0.5)
            show_books(content.items[top], books, score)

# ---------------------------------------------------------------- user recommendations
with tab_user:
    st.subheader("Recommendations for an existing reader")
    activity = train.groupby("User-ID").size().sort_values(ascending=False)
    default_user = int(activity.index[len(activity) // 4])
    user_id = st.number_input("User ID (must appear in the training data)", value=default_user, step=1)
    model = models[model_name]
    if user_id not in model.users:
        st.warning("This user has no ratings in the training data (cold start). Showing popular books instead.")
        stats = models["Popularity"].book_stats.head(top_n)
        show_books(stats.index, books, stats["weighted_rating"])
    else:
        history = train[train["User-ID"] == user_id].sort_values("Book-Rating", ascending=False).head(10)
        st.markdown(f"**Reading history (top rated, {int((train['User-ID'] == user_id).sum())} ratings in total)**")
        hist = books.reindex(history["ISBN"])[["Book-Title", "Book-Author"]].copy()
        hist["Rating"] = history["Book-Rating"].to_numpy()
        hist.index = range(1, len(hist) + 1)
        st.table(hist)

        batch = model.score_batch([user_id])
        top = top_k_items(model, batch.rank, batch.rows, popularity_scores, top_n)[0]
        st.markdown(f"**Top {top_n} recommendations ({model_name})**")
        show_books(model.items[top], books)
