
import numpy as np

from movies.services.preprocessing import GENRE_COLUMNS


def recommend_movies(
    movie_id,
    movies,
    scaled_features,
    n_recommendations=5
):
    """
    Recommande des films similaires à un film sélectionné.

    Si le film appartient à un cluster :
        Utilise la distance euclidienne dans le même cluster.

    Si le film est du bruit (-1) :
        Utilise la similarité de Jaccard sur les genres.
    """

    # Vérifier que le film existe
    selected = movies[movies["movie_id"] == movie_id]

    if selected.empty:
        return None

    # Position du film dans le DataFrame
    selected_index = selected.index[0]

    # Récupérer son cluster
    cluster_id = selected.iloc[0]["cluster_id"]

    # Exclure le film sélectionné
    candidates = movies[movies["movie_id"] != movie_id].copy()

    if candidates.empty:
        return candidates

    # CAS 1 : Le film appartient à un cluster
    if cluster_id != -1:

        # Garder uniquement les films du même cluster
        candidates = candidates[
            candidates["cluster_id"] == cluster_id
        ].copy()

        if candidates.empty:
            return candidates

        # Calculer les distances euclidiennes
        distances = []

        for index in candidates.index:
            distance = np.linalg.norm(
                scaled_features[selected_index]
                - scaled_features[index]
            )

            distances.append(distance)

        candidates["distance"] = distances

        # Les distances les plus petites sont prioritaires
        candidates = candidates.sort_values(
            by=["distance", "average_rating"],
            ascending=[True, False]
        )

        candidates["recommendation_type"] = "Même cluster"

    # CAS 2 : Le film est considéré comme du bruit
    else:

        # Comparer les genres avec l'indice de Jaccard
        selected_genres = movies.loc[
            selected_index, GENRE_COLUMNS
        ].to_numpy(dtype=bool)

        similarities = []

        for index in candidates.index:

            candidate_genres = movies.loc[
                index, GENRE_COLUMNS
            ].to_numpy(dtype=bool)

            intersection = np.logical_and(
                selected_genres,
                candidate_genres
            ).sum()

            union = np.logical_or(
                selected_genres,
                candidate_genres
            ).sum()

            similarity = (
                intersection / union if union > 0 else 0
            )

            similarities.append(similarity)

        candidates["similarity"] = similarities

        candidates = candidates.sort_values(
            by=["similarity", "average_rating"],
            ascending=[False, False]
        )

        candidates["recommendation_type"] = "Genres similaires"

    return candidates.head(n_recommendations)
