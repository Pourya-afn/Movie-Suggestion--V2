
from pathlib import Path
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent

NOTEBOOK_PATH = BASE_DIR / "data_preprocessing.ipynb"

ARTIFACT_PATH = BASE_DIR / "artifacts" / "movie_data.joblib"


class ProjectFilesMissingError(FileNotFoundError):
    pass


class MovieNotFoundError(ValueError):
    pass

df = None

overview_vectors = None
genres_vectors = None
keywords_vectors = None
crew_vectors = None
cast_vectors = None

WEIGHTS = None

def check_project_files():

    if ARTIFACT_PATH.exists():
        print("Project files are ready.")
        return True

    print("Joblib file not found. Running notebook...")

    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(
            f"Notebook not found: {NOTEBOOK_PATH}"
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to", "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=-1",
            str(NOTEBOOK_PATH)
        ],
        cwd=BASE_DIR,
        check=True
    )

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            "Notebook executed, but movie_data.joblib was not created."
        )

    print("Project files created successfully.")

    return True

def load_data():

    global df
    global overview_vectors
    global genres_vectors
    global keywords_vectors
    global crew_vectors
    global cast_vectors
    global WEIGHTS

    # Check existence without running the notebook
    if not ARTIFACT_PATH.exists():

        raise ProjectFilesMissingError(
            "Joblib file does not exist. "
            "Please go to the main menu and click "
            "'Check Project Files'."
        )

    data = joblib.load(ARTIFACT_PATH)

    df = data["df"]

    overview_vectors = data["overview_vectors"]
    genres_vectors = data["genres_vectors"]
    keywords_vectors = data["keywords_vectors"]
    crew_vectors = data["crew_vectors"]
    cast_vectors = data["cast_vectors"]

    WEIGHTS = data["weights"]

    print("Data loaded successfully.")

    return True


def _ensure_data_loaded():

    if not ARTIFACT_PATH.exists():

        raise ProjectFilesMissingError(
            "Joblib file does not exist. "
            "Please go to the main menu and click "
            "'Check Project Files'."
        )

    if df is None:
        load_data()


def _find_movie_index(movie_name):

    _ensure_data_loaded()

    movie_indices = df.index[
        df["original_title"].str.casefold()
        == movie_name.casefold()
    ].tolist()

    if not movie_indices:
        raise MovieNotFoundError(
            f"Movie '{movie_name}' was not found."
        )

    return movie_indices[0]


def _calculate_scores(movie_index):

    matrices = {
        "overview": overview_vectors,
        "genres": genres_vectors,
        "keywords": keywords_vectors,
        "crew": crew_vectors,
        "cast": cast_vectors
    }

    scores = {}

    final_scores = np.zeros(len(df))

    for name, matrix in matrices.items():

        similarity = cosine_similarity(
            matrix[movie_index],
            matrix
        ).flatten()

        scores[name] = similarity

        final_scores += similarity * WEIGHTS[name]

    return scores, final_scores


def get_search_suggestions(query, limit=10):

    _ensure_data_loaded()

    if not query.strip():
        return []

    matches = df.loc[
        df["original_title"].str.casefold().str.startswith(
            query.casefold()
        ),
        "original_title"
    ]

    return matches.drop_duplicates().head(limit).tolist()


def recommend(movie_name, top_n=5):

    movie_index = _find_movie_index(movie_name)

    _, final_scores = _calculate_scores(movie_index)

    top_indices = np.argsort(final_scores)[::-1]

    top_indices = [
        i for i in top_indices
        if i != movie_index
    ][:top_n]

    results = []

    for i in top_indices:

        results.append({
            "Title": df.iloc[i]["original_title"],
            "Similarity": round(final_scores[i], 4)
        })

    return pd.DataFrame(results)


def recommend_detailed(movie_name, top_n=5):

    movie_index = _find_movie_index(movie_name)

    scores, final_scores = _calculate_scores(movie_index)

    top_indices = np.argsort(final_scores)[::-1]

    top_indices = [
        i for i in top_indices
        if i != movie_index
    ][:top_n]

    results = []

    for i in top_indices:

        results.append({
            "Title": df.iloc[i]["original_title"],
            "Overview": round(scores["overview"][i], 3),
            "Genres": round(scores["genres"][i], 3),
            "Keywords": round(scores["keywords"][i], 3),
            "Crew": round(scores["crew"][i], 3),
            "Cast": round(scores["cast"][i], 3),
            "Final Score": round(final_scores[i], 3)
        })

    return pd.DataFrame(results)
