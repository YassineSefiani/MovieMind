
from django.urls import path
from movies import views


urlpatterns = [
    # Dashboard
    path(
        "",
        views.dashboard,
        name="dashboard"
    ),

    # Catalogue
    path(
        "movies/",
        views.movie_list,
        name="movie_list"
    ),

    path(
        "movies/<int:movie_id>/",
        views.movie_detail,
        name="movie_detail"
    ),

    # DBSCAN
    path(
        "clustering/",
        views.clustering,
        name="clustering"
    ),

    # ML Comparison Lab
    path(
        "ml-comparison/",
        views.ml_comparison,
        name="ml_comparison"
    ),

    # Statistiques
    path(
        "statistics/",
        views.statistics,
        name="statistics"
    ),

    # User Analytics
    path(
        "analytics/",
        views.analytics,
        name="analytics"
    ),

    path(
        "analytics/filtered/",
        views.filtered_analytics,
        name="filtered_analytics"
    ),

    # Collaborative Recommendations
    path(
        "recommendations/",
        views.collaborative_recommendations,
        name="collaborative_recommendations"
    ),

    # Hybrid Recommendations
    path(
        "recommendations/hybrid/",
        views.hybrid_recommendations,
        name="hybrid_recommendations"
    ),
]
