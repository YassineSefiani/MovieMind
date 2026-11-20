
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Les 19 genres de MovieLens 100K
GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation",
    "Children", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War", "Western"
]


def preprocess_movies(movies):
    """
    Prépare les données des films pour l'algorithme DBSCAN.

    Paramètre :
        movies : DataFrame contenant les films MovieLens.

    Retourne :
        movies : DataFrame nettoyé.
        scaled_features : matrice numérique normalisée.
        scaler : StandardScaler utilisé.
    """

    # Copie pour ne pas modifier le DataFrame original
    movies = movies.copy()

    # Sélection des caractéristiques utiles
    feature_columns = GENRE_COLUMNS + [
        "average_rating",
        "rating_count"
    ]

    features = movies[feature_columns].copy()

    # Traitement des valeurs manquantes
    features = features.fillna(0)

    # Transformation logarithmique du nombre de notes
    features["rating_count"] = np.log1p(
        features["rating_count"]
    )

    # Normalisation des caractéristiques
    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    return movies, scaled_features, scaler
