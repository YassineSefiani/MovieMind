
from django.shortcuts import render, get_object_or_404
from django.db.models import Avg, Q, Count
from django.core.paginator import Paginator

from movies.models import Movie
from movies.services.clustering_service import run_clustering

from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.recommender import recommend_movies


def dashboard(request):
    total_movies = Movie.objects.count()

    average_rating = Movie.objects.aggregate(
        average=Avg("average_rating")
    )["average"] or 0

    total_clusters = (
        Movie.objects.exclude(cluster_id__isnull=True)
        .exclude(cluster_id=-1)
        .values("cluster_id")
        .distinct()
        .count()
    )

    noise_movies = Movie.objects.filter(
        cluster_id=-1
    ).count()

    # Récupérer les 6 films les plus récents
    # sans afficher deux fois le même titre.
    recent_movies = []
    seen_titles = set()

    movies = Movie.objects.order_by(
        "-release_year",
        "title",
        "movie_id"
    )

    for movie in movies:
        normalized_title = movie.title.strip().casefold()

        if normalized_title not in seen_titles:
            recent_movies.append(movie)
            seen_titles.add(normalized_title)

        if len(recent_movies) == 6:
            break

    context = {
        "total_movies": total_movies,
        "average_rating": round(average_rating, 2),
        "total_clusters": total_clusters,
        "noise_movies": noise_movies,
        "recent_movies": recent_movies,
    }

    return render(request, "movies/dashboard.html", context)



def movie_list(request):
    movies = Movie.objects.all().order_by("title")

    search_query = request.GET.get("q", "").strip()

    if search_query:
        movies = movies.filter(
            Q(title__icontains=search_query)
            | Q(genres__icontains=search_query)
        )

    paginator = Paginator(movies, 20)
    page_obj = paginator.get_page(request.GET.get("page"))

    context = {
        "page_obj": page_obj,
        "movies": page_obj.object_list,
        "search_query": search_query,
        "total_results": paginator.count,
    }

    return render(request, "movies/movie_list.html", context)


def movie_detail(request, movie_id):
    movie = get_object_or_404(
        Movie,
        movie_id=movie_id
    )

    # Charger les données MovieLens
    movies_data = load_movies_data()

    # Récupérer les clusters enregistrés dans la base de données
    cluster_mapping = dict(
        Movie.objects.values_list("movie_id", "cluster_id")
    )

    movies_data["cluster_id"] = movies_data["movie_id"].map(
        cluster_mapping
    )

    # Préparer les caractéristiques des films
    movies_data, scaled_features, scaler = preprocess_movies(
        movies_data
    )

    # Générer les recommandations
    recommendations_df = recommend_movies(
        movie_id=movie.movie_id,
        movies=movies_data,
        scaled_features=scaled_features,
        n_recommendations=5
    )

    # Récupérer les objets Movie correspondants
    recommended_movies = []

    recommendation_type = None

    if recommendations_df is not None and not recommendations_df.empty:

        recommended_ids = recommendations_df["movie_id"].astype(int).tolist()

        movies_by_id = {
            item.movie_id: item
            for item in Movie.objects.filter(
                movie_id__in=recommended_ids
            )
        }

        recommended_movies = [
            movies_by_id[movie_id]
            for movie_id in recommended_ids
            if movie_id in movies_by_id
        ]

        recommendation_type = recommendations_df.iloc[0][
            "recommendation_type"
        ]

    context = {
        "movie": movie,
        "recommended_movies": recommended_movies,
        "recommendation_type": recommendation_type,
    }

    return render(
        request,
        "movies/movie_detail.html",
        context
    )


def clustering(request):
    """
    Page permettant de lancer DBSCAN depuis le site.
    """

    results = None
    error = None

    # Valeurs par défaut
    eps = 1.5
    min_samples = 10

    if request.method == "POST":

        try:
            eps = float(request.POST.get("eps", 1.5))
            min_samples = int(request.POST.get("min_samples", 10))

            if eps <= 0:
                raise ValueError("La valeur de eps doit être supérieure à 0.")

            if min_samples < 2:
                raise ValueError("min_samples doit être supérieur ou égal à 2.")

            # Lancer DBSCAN et enregistrer les résultats
            results = run_clustering(
                eps=eps,
                min_samples=min_samples
            )

        except ValueError as exception:
            error = str(exception)

    # Statistiques actuellement enregistrées dans SQLite
    total_clusters = (
        Movie.objects.exclude(cluster_id__isnull=True)
        .exclude(cluster_id=-1)
        .values("cluster_id")
        .distinct()
        .count()
    )

    noise_movies = Movie.objects.filter(
        cluster_id=-1
    ).count()

    analyzed_movies = Movie.objects.exclude(
        cluster_id__isnull=True
    ).count()

    context = {
        "results": results,
        "error": error,
        "eps": eps,
        "min_samples": min_samples,
        "total_clusters": total_clusters,
        "noise_movies": noise_movies,
        "analyzed_movies": analyzed_movies,
    }

    return render(request, "movies/clustering.html", context)

def statistics(request):
    """
    Page des statistiques et de l'exploration des clusters DBSCAN.
    """

    # Statistiques générales
    total_movies = Movie.objects.count()

    analyzed_movies = Movie.objects.exclude(
        cluster_id__isnull=True
    ).count()

    noise_movies = Movie.objects.filter(
        cluster_id=-1
    ).count()

    clusters = (
        Movie.objects
        .exclude(cluster_id__isnull=True)
        .exclude(cluster_id=-1)
        .values("cluster_id")
        .annotate(movie_count=Count("id"))
        .order_by("cluster_id")
    )

    total_clusters = len(clusters)

    average_rating = Movie.objects.aggregate(
        average=Avg("average_rating")
    )["average"] or 0

    # Répartition des films par cluster
    cluster_labels = [
        f"Cluster {item['cluster_id']}"
        for item in clusters
    ]

    cluster_counts = [
        item["movie_count"]
        for item in clusters
    ]

    # Ajouter les films bruit au graphique
    cluster_labels.append("Bruit")
    cluster_counts.append(noise_movies)

    # Genres les plus représentés
    from collections import Counter

    genre_counter = Counter()

    for movie in Movie.objects.all().only("genres"):
        if movie.genres:
            genres = [
                genre.strip()
                for genre in movie.genres.split(",")
                if genre.strip()
            ]
            genre_counter.update(genres)

    top_genres = genre_counter.most_common(10)

    genre_labels = [
        genre[0] for genre in top_genres
    ]

    genre_counts = [
        genre[1] for genre in top_genres
    ]

    # Distribution des notes moyennes
    rating_ranges = [
        {"label": "0 - 1", "min": 0, "max": 1},
        {"label": "1 - 2", "min": 1, "max": 2},
        {"label": "2 - 3", "min": 2, "max": 3},
        {"label": "3 - 4", "min": 3, "max": 4},
        {"label": "4 - 5", "min": 4, "max": 5.01},
    ]

    rating_labels = []
    rating_counts = []

    for rating_range in rating_ranges:
        count = Movie.objects.filter(
            average_rating__gte=rating_range["min"],
            average_rating__lt=rating_range["max"]
        ).count()

        rating_labels.append(rating_range["label"])
        rating_counts.append(count)

    context = {
        "total_movies": total_movies,
        "analyzed_movies": analyzed_movies,
        "noise_movies": noise_movies,
        "total_clusters": total_clusters,
        "average_rating": round(average_rating, 2),

        "cluster_labels": cluster_labels,
        "cluster_counts": cluster_counts,

        "genre_labels": genre_labels,
        "genre_counts": genre_counts,

        "rating_labels": rating_labels,
        "rating_counts": rating_counts,
    }

    return render(
        request,
        "movies/statistics.html",
        context
    )
