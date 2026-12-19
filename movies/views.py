import pandas as pd
from django.shortcuts import render, get_object_or_404
from django.db.models import Avg, Q, Count
from django.core.paginator import Paginator

from movies.models import Movie, UserProfile
from movies.services.clustering_service import run_clustering

from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.recommender import recommend_movies
from movies.services import analytics as analytics_service
from movies.services.collaborative_filtering import (
    build_user_item_matrix,
    calculate_user_similarity,
    recommend_movies_collaborative
)
from movies.services.hybrid_recommender import recommend_hybrid
from movies.services.ml_comparison import (
    run_model_comparison,
    compare_cluster_counts,
    find_best_cluster_count
)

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



def analytics(request):
    """
    Page d'analyse démographique et comportementale
    des utilisateurs MovieLens.
    """

    # 1. Statistiques générales
    general_stats = analytics_service.get_general_statistics()

    # 2. Analyse démographique
    gender_distribution = analytics_service.get_gender_distribution()
    age_distribution = analytics_service.get_age_distribution()
    occupation_distribution = analytics_service.get_occupation_distribution()

    # 3. Analyse des évaluations
    gender_ratings = analytics_service.get_average_rating_by_gender()
    age_ratings = analytics_service.get_average_rating_by_age()

    # 4. Préférences cinématographiques
    genre_preferences = analytics_service.get_genre_preferences()
    genre_gender = analytics_service.get_genre_preferences_by_gender()
    genre_age = analytics_service.get_genre_preferences_by_age()

    # 5. Analyse de l'activité des utilisateurs
    activity_stats = analytics_service.get_user_activity_statistics()
    activity_distribution = analytics_service.get_user_activity_distribution()

    most_active_users = analytics_service.get_most_active_users(10)
    least_active_users = analytics_service.get_least_active_users(10)

    # 6. Préparer les données pour Chart.js
    context = {
        # Statistiques générales
        "total_users": general_stats["total_users"],
        "total_ratings": general_stats["total_ratings"],
        "average_rating": round(
            general_stats["average_rating"] or 0, 2
        ),

        # Répartition par sexe
        "gender_labels": [
            "Hommes" if item["gender"] == "M" else "Femmes"
            for item in gender_distribution
        ],
        "gender_counts": [
            item["total"] for item in gender_distribution
        ],

        # Répartition par âge
        "age_labels": [
            item["age_group"] for item in age_distribution
        ],
        "age_counts": [
            item["total"] for item in age_distribution
        ],

        # Répartition par profession
        "occupation_labels": [
            item["occupation"]
            for item in occupation_distribution[:10]
        ],
        "occupation_counts": [
            item["total"]
            for item in occupation_distribution[:10]
        ],

        # Notes moyennes selon le sexe
        "rating_gender_labels": [
            "Femmes" if item["user__gender"] == "F" else "Hommes"
            for item in gender_ratings
        ],
        "rating_gender_values": [
            round(item["average_rating"] or 0, 2)
            for item in gender_ratings
        ],

        # Notes moyennes selon l'âge
        "rating_age_labels": [
            item["age_group"] for item in age_ratings
        ],
        "rating_age_values": [
            round(item["average_rating"] or 0, 2)
            for item in age_ratings
        ],

        # Préférences par genre
        "genre_preferences": genre_preferences,

        # Préférences par sexe
        "genre_gender": genre_gender,

        # Préférences par tranche d'âge
        "genre_age": genre_age,

        # Statistiques d'activité
        "activity_stats": activity_stats,

        # Répartition de l'activité
        "activity_labels": [
            item["activity_level"]
            for item in activity_distribution
        ],
        "activity_counts": [
            item["total_users"]
            for item in activity_distribution
        ],

        # Utilisateurs les plus et les moins actifs
        "most_active_users": most_active_users,
        "least_active_users": least_active_users,
    }

    return render(
        request,
        "movies/analytics.html",
        context
    )



def filtered_analytics(request):
    """
    Analyse interactive des évaluations selon
    le profil démographique des utilisateurs.
    """

    gender = request.GET.get("gender", "")
    min_age = request.GET.get("min_age", "")
    max_age = request.GET.get("max_age", "")
    occupation = request.GET.get("occupation", "")

    # Validation des âges
    try:
        min_age = int(min_age) if min_age else None
        max_age = int(max_age) if max_age else None

        if min_age is not None and min_age < 0:
            raise ValueError

        if max_age is not None and max_age < 0:
            raise ValueError

        if (
            min_age is not None
            and max_age is not None
            and min_age > max_age
        ):
            raise ValueError

    except ValueError:
        min_age = None
        max_age = None

    if gender not in ["", "M", "F"]:
        gender = ""

    if occupation and not UserProfile.objects.filter(
        occupation=occupation
    ).exists():
        occupation = ""

    results = analytics_service.get_filtered_rating_statistics(
        gender=gender or None,
        min_age=min_age,
        max_age=max_age,
        occupation=occupation or None
    )

    occupations = (
        UserProfile.objects
        .values_list("occupation", flat=True)
        .distinct()
        .order_by("occupation")
    )

    context = {
        "results": results,
        "gender": gender,
        "min_age": min_age,
        "max_age": max_age,
        "occupation": occupation,
        "occupations": occupations,
    }

    return render(
        request,
        "movies/filtered_analytics.html",
        context
    )


def collaborative_recommendations(request):
    """
    Génère des recommandations personnalisées
    avec User-Based Collaborative Filtering.
    """

    users = UserProfile.objects.order_by("user_id")

    selected_user_id = request.GET.get("user_id", "")
    selected_user = None
    recommendations = []
    error = None

    if selected_user_id:
        try:
            selected_user_id = int(selected_user_id)

            selected_user = UserProfile.objects.filter(
                user_id=selected_user_id
            ).first()

            if selected_user is None:
                error = "Utilisateur introuvable."

            else:
                # Construire la matrice User-Item
                matrix = build_user_item_matrix()

                if selected_user_id not in matrix.index:
                    error = "Cet utilisateur ne possède aucune évaluation."

                else:
                    # Calculer les similarités
                    similarity_df = calculate_user_similarity(matrix)

                    # Générer les recommandations
                    results = recommend_movies_collaborative(
                        matrix=matrix,
                        similarity_df=similarity_df,
                        user_id=selected_user_id,
                        k=10,
                        n=10,
                        min_support=5
                    )

                    # Vérifier que des recommandations existent
                    if not results.empty:

                        movie_ids = results["movie_id"].tolist()

                        movies_by_id = {
                            movie.movie_id: movie
                            for movie in Movie.objects.filter(
                                movie_id__in=movie_ids
                            )
                        }

                        for _, row in results.iterrows():
                            movie = movies_by_id.get(row["movie_id"])

                            if movie:
                                recommendations.append({
                                    "movie": movie,
                                    "predicted_rating": round(
                                        float(row["predicted_rating"]), 2
                                    ),
                                    "neighbors_who_rated": int(
                                        row["neighbors_who_rated"]
                                    )
                                })

        except (ValueError, TypeError):
            error = "Identifiant utilisateur invalide."

    context = {
        "users": users,
        "selected_user": selected_user,
        "recommendations": recommendations,
        "error": error,
    }

    return render(
        request,
        "movies/recommendations.html",
        context
    )


def hybrid_recommendations(request):
    """
    Génère des recommandations personnalisées
    avec Hybrid Filtering.
    """

    users = UserProfile.objects.order_by("user_id")

    selected_user_id = request.GET.get("user_id", "")
    selected_user = None
    recommendations = []
    error = None

    if selected_user_id:
        try:
            selected_user_id = int(selected_user_id)

            selected_user = UserProfile.objects.filter(
                user_id=selected_user_id
            ).first()

            if selected_user is None:
                error = "Utilisateur introuvable."

            else:
                results = recommend_hybrid(
                    user_id=selected_user_id,
                    n=10,
                    alpha=0.1,
                    k=10,
                    min_support=5
                )

                if results.empty:
                    error = (
                        "Aucune recommandation disponible "
                        "pour cet utilisateur."
                    )

                else:
                    movie_ids = results["movie_id"].astype(int).tolist()

                    movies_by_id = {
                        movie.movie_id: movie
                        for movie in Movie.objects.filter(
                            movie_id__in=movie_ids
                        )
                    }

                    for _, row in results.iterrows():

                        movie = movies_by_id.get(int(row["movie_id"]))

                        if movie:
                            recommendations.append({
                                "movie": movie,
                                "content_score": (
                                    round(float(row["content_score"]), 3)
                                    if pd.notna(row["content_score"])
                                    else None
                                ),
                                "collaborative_score": (
                                    round(float(row["collaborative_score"]), 3)
                                    if pd.notna(row["collaborative_score"])
                                    else None
                                ),
                                "hybrid_score": round(
                                    float(row["hybrid_score"]), 3
                                )
                            })

        except (ValueError, TypeError):
            error = "Identifiant utilisateur invalide."

    context = {
        "users": users,
        "selected_user": selected_user,
        "recommendations": recommendations,
        "error": error,
    }

    return render(
        request,
        "movies/hybrid_recommendations.html",
        context
    )


def ml_comparison(request):
    """
    Page de comparaison des algorithmes de clustering
    et d'optimisation de leurs hyperparamètres.
    """

    # 1. Comparaison des trois algorithmes
    comparison = run_model_comparison(
        eps=1.5,
        min_samples=10,
        n_clusters=23
    )

    # Identifier les meilleurs algorithmes selon chaque métrique
    valid_results = [
        result for result in comparison["results"]
        if result["silhouette_score"] is not None
    ]

    best_silhouette = max(
        valid_results,
        key=lambda x: x["silhouette_score"]
    ) if valid_results else None

    best_davies_bouldin = min(
        valid_results,
        key=lambda x: x["davies_bouldin_score"]
    ) if valid_results else None

    best_calinski_harabasz = max(
        valid_results,
        key=lambda x: x["calinski_harabasz_score"]
    ) if valid_results else None

    # 2. Comparaison selon différentes valeurs de K
    k_comparison = compare_cluster_counts(
        k_values=(5, 10, 15, 20, 23, 25, 30)
    )

    optimization = None
    error_message = None

    # 3. Recherche automatique du meilleur K
    if request.method == "POST":

        model_name = request.POST.get(
            "model_name",
            "KMeans"
        )

        try:
            max_k = int(request.POST.get("max_k", 40))

            if model_name not in ["KMeans", "Agglomerative"]:
                raise ValueError("Algorithme non valide.")

            if not 3 <= max_k <= 80:
                raise ValueError(
                    "Le nombre maximal de clusters doit être "
                    "compris entre 3 et 80."
                )

            optimization = find_best_cluster_count(
                model_name=model_name,
                k_values=range(2, max_k + 1)
            )

        except (ValueError, TypeError) as exception:
            error_message = str(exception)

    # 4. Préparer les données des graphiques

    # Récupérer les différentes valeurs de K
    k_values = sorted({
        result["n_clusters_requested"]
        for result in k_comparison
    })

    # Séparer les résultats des deux algorithmes
    kmeans_results = {
        result["n_clusters_requested"]: result["silhouette_score"]
        for result in k_comparison
        if result["model"] == "K-Means"
    }

    agglomerative_results = {
        result["n_clusters_requested"]: result["silhouette_score"]
        for result in k_comparison
        if result["model"] == "Agglomerative"
    }

    chart_data = {
        "algorithms": [
            result["model"]
            for result in comparison["results"]
        ],

        "silhouette": [
            result["silhouette_score"]
            for result in comparison["results"]
        ],

        "davies_bouldin": [
            result["davies_bouldin_score"]
            for result in comparison["results"]
        ],

        "execution_time": [
            result["execution_time"]
            for result in comparison["results"]
        ],

        # Comparaison selon K
        "k_labels": k_values,

        "kmeans_silhouette": [
            kmeans_results.get(k)
            for k in k_values
        ],

        "agglomerative_silhouette": [
            agglomerative_results.get(k)
            for k in k_values
        ],
    }

    # 5. Préparer le contexte
    context = {
        "comparison": comparison,
        "k_comparison": k_comparison,
        "optimization": optimization,
        "error_message": error_message,
        "chart_data": chart_data,
        "best_silhouette": best_silhouette,
        "best_davies_bouldin": best_davies_bouldin,
        "best_calinski_harabasz": best_calinski_harabasz,
    }

    return render(
        request,
        "movies/ml_comparison.html",
        context
    )
