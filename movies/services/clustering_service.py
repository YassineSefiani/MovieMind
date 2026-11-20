
from django.db import transaction

from movies.models import Movie

from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.dbscan_engine import apply_dbscan


def run_clustering(eps=1.5, min_samples=10):
    """
    Exécute DBSCAN sur les films MovieLens
    et enregistre les résultats dans SQLite.
    """

    # 1. Charger les données
    movies_data = load_movies_data()

    # 2. Prétraiter les caractéristiques
    movies_data, scaled_features, scaler = preprocess_movies(
        movies_data
    )

    # 3. Appliquer DBSCAN
    labels, results = apply_dbscan(
        scaled_features,
        eps=eps,
        min_samples=min_samples
    )

    # 4. Associer chaque film à son cluster
    movies_by_id = Movie.objects.in_bulk(
        field_name="movie_id"
    )

    movies_to_update = []

    for movie_id, cluster_id in zip(
        movies_data["movie_id"],
        labels
    ):
        movie = movies_by_id.get(int(movie_id))

        if movie is not None:
            movie.cluster_id = int(cluster_id)
            movies_to_update.append(movie)

    # 5. Enregistrer les résultats dans la base
    with transaction.atomic():
        Movie.objects.bulk_update(
            movies_to_update,
            ["cluster_id"],
            batch_size=500
        )

    # 6. Retourner les statistiques
    results["updated_movies"] = len(movies_to_update)

    return results
