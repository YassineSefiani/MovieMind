
import pandas as pd

from movies.models import Movie, Rating

from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.recommender import recommend_movies

from movies.services.collaborative_filtering import (
    build_user_item_matrix,
    calculate_user_similarity,
    recommend_movies_collaborative
)


def recommend_hybrid(
    user_id,
    n=10,
    alpha=0.1,
    k=10,
    min_support=5,
    min_user_rating=4,
    candidate_pool=50
):
    """
    Génère des recommandations hybrides pour un utilisateur.

    Combine :
        - Content-Based Filtering
        - Collaborative Filtering

    Retourne un DataFrame contenant les meilleurs films.
    """

    # Vérifier les paramètres
    if not 0 <= alpha <= 1:
        raise ValueError("alpha doit être compris entre 0 et 1.")

    # --------------------------------------------------
    # 1. Récupérer les évaluations de l'utilisateur
    # --------------------------------------------------

    user_ratings = pd.DataFrame(
        list(
            Rating.objects.filter(
                user__user_id=user_id
            ).values(
                "movie__movie_id",
                "rating"
            )
        )
    )

    if user_ratings.empty:
        return pd.DataFrame()

    # Films appréciés par l'utilisateur
    liked_movies = user_ratings[
        user_ratings["rating"] >= min_user_rating
    ]

    # Films déjà évalués
    already_rated = set(
        user_ratings["movie__movie_id"].astype(int)
    )

    # --------------------------------------------------
    # 2. Content-Based Filtering
    # --------------------------------------------------

    content_scores = {}

    if not liked_movies.empty:

        movies_data = load_movies_data()

        # Récupérer les clusters DBSCAN enregistrés
        cluster_mapping = dict(
            Movie.objects.values_list(
                "movie_id",
                "cluster_id"
            )
        )

        movies_data["cluster_id"] = (
            movies_data["movie_id"].map(cluster_mapping)
        )

        # Préparer les caractéristiques
        movies_data, scaled_features, scaler = (
            preprocess_movies(movies_data)
        )

        # Parcourir les films appréciés
        for _, user_rating in liked_movies.iterrows():

            movie_id = int(user_rating["movie__movie_id"])

            selected_movie = movies_data[
                movies_data["movie_id"] == movie_id
            ]

            if selected_movie.empty:
                continue

            cluster_id = selected_movie.iloc[0]["cluster_id"]

            # Ignorer les films sans cluster calculé
            if pd.isna(cluster_id):
                continue

            # Générer des films similaires
            similar_movies = recommend_movies(
                movie_id=movie_id,
                movies=movies_data,
                scaled_features=scaled_features,
                n_recommendations=candidate_pool
            )

            if similar_movies is None or similar_movies.empty:
                continue

            # Pondération selon la note donnée au film
            preference_weight = float(
                user_rating["rating"]
            ) / 5.0

            for _, candidate in similar_movies.iterrows():

                candidate_id = int(candidate["movie_id"])

                if candidate_id in already_rated:
                    continue

                # Convertir la distance ou Jaccard en score
                if "similarity" in candidate.index:
                    score = float(candidate["similarity"])

                elif "distance" in candidate.index:
                    distance = float(candidate["distance"])
                    score = 1 / (1 + distance)

                else:
                    continue

                if candidate_id not in content_scores:
                    content_scores[candidate_id] = {
                        "weighted_score": 0,
                        "total_weight": 0
                    }

                content_scores[candidate_id][
                    "weighted_score"
                ] += score * preference_weight

                content_scores[candidate_id][
                    "total_weight"
                ] += preference_weight

    # Calculer le score Content-Based moyen
    for movie_id in content_scores:

        data = content_scores[movie_id]

        content_scores[movie_id] = (
            data["weighted_score"] / data["total_weight"]
            if data["total_weight"] > 0 else 0
        )

    # --------------------------------------------------
    # 3. Collaborative Filtering
    # --------------------------------------------------

    matrix = build_user_item_matrix()

    collaborative_scores = {}

    if not matrix.empty and user_id in matrix.index:

        similarity_df = calculate_user_similarity(matrix)

        collaborative_results = recommend_movies_collaborative(
            matrix=matrix,
            similarity_df=similarity_df,
            user_id=user_id,
            k=k,
            n=candidate_pool,
            min_support=min_support
        )

        if not collaborative_results.empty:

            for _, row in collaborative_results.iterrows():

                movie_id = int(row["movie_id"])

                # Normaliser la note prédite entre 0 et 1
                predicted_rating = float(
                    row["predicted_rating"]
                )

                collaborative_scores[movie_id] = max(
                    0,
                    min(1, (predicted_rating - 1) / 4)
                )

    # --------------------------------------------------
    # 4. Combiner les deux approches
    # --------------------------------------------------

    candidate_ids = (
        set(content_scores.keys())
        | set(collaborative_scores.keys())
    )

    if not candidate_ids:
        return pd.DataFrame()

    
    results = []

    for movie_id in candidate_ids:

        cb_score = content_scores.get(movie_id, 0)
        cf_score = collaborative_scores.get(movie_id, 0)

        # Combinaison pondérée
        hybrid_score = (
            alpha * cb_score
            + (1 - alpha) * cf_score
        )

        results.append({
            "movie_id": movie_id,
            "content_score": cb_score if movie_id in content_scores else None,
            "collaborative_score": cf_score if movie_id in collaborative_scores else None,
            "hybrid_score": hybrid_score
        })

    results = pd.DataFrame(results)


    # --------------------------------------------------
    # 5. Ajouter les titres et les notes prédites
    # --------------------------------------------------

    titles = dict(
        Movie.objects.filter(
            movie_id__in=candidate_ids
        ).values_list(
            "movie_id",
            "title"
        )
    )

    results["title"] = results["movie_id"].map(titles)

    results = results.dropna(subset=["title"])

    results = results.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(n)

    return results[
        [
            "movie_id",
            "title",
            "content_score",
            "collaborative_score",
            "hybrid_score"
        ]
    ].reset_index(drop=True)
