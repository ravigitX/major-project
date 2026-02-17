from flask import Flask, render_template, request
import pickle
import numpy as np
import os
import sys
import pandas as pd

# Get project root safely
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add recommender module path
sys.path.append(os.path.join(BASE_DIR, "recommender"))
from hybrid_model import recommend

# Load artifacts
with open(os.path.join(BASE_DIR, "data", "user_profiles.pkl"), "rb") as f:
    USER_PROFILES = pickle.load(f)

with open(os.path.join(BASE_DIR, "data", "movie_vectors.pkl"), "rb") as f:
    MOVIE_VECTORS = pickle.load(f)

with open(os.path.join(BASE_DIR, "data", "user_sequences.pkl"), "rb") as f:
    USER_SEQUENCES = pickle.load(f)

movies = pd.read_csv(
    os.path.join(BASE_DIR, "data", "movielens_100k", "u.item"),
    sep="|",
    encoding="latin-1",
    header=None
)

movies = movies[[0, 1]]
movies.columns = ["movie_id", "title"]
movie_id_to_title = dict(zip(movies.movie_id, movies.title))

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None

    if request.method == "POST":
        user_id = int(request.form["user_id"])

        results = recommend(
            user_id,
            USER_PROFILES,
            USER_SEQUENCES,
            MOVIE_VECTORS,
            k_users=10,
            top_n=10
        )

        recommendations = [
            (movie_id, movie_id_to_title.get(movie_id, "Unknown"), round(score, 4))
            for movie_id, score in results
        ]

    return render_template("index.html", recommendations=recommendations)


if __name__ == "__main__":
    from waitress import serve
    print("Running production WSGI server...")
    serve(app, host="0.0.0.0", port=5000)

