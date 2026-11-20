from django.urls import path
from movies import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),

    path("movies/", views.movie_list, name="movie_list"),

    path(
        "movies/<int:movie_id>/",
        views.movie_detail,
        name="movie_detail"
    ),

    path(
        "clustering/",
        views.clustering,
        name="clustering"
    ),

    path(
        "statistics/",
        views.statistics,
        name="statistics"
    ),
]