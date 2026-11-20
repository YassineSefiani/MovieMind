
from movies.services.data_loader import load_movies_data
from movies.services.preprocessing import preprocess_movies
from movies.services.dbscan_engine import apply_dbscan
from movies.services.recommender import recommend_movies

# 1. Charger les données
movies = load_movies_data()

# 2. Prétraiter
movies, scaled_features, scaler = preprocess_movies(movies)

# 3. Appliquer DBSCAN
labels, results = apply_dbscan(
    scaled_features,
    eps=1.5,
    min_samples=10
)

movies["cluster_id"] = labels

# 4. Choisir un film appartenant à un cluster
clustered_movie = movies[movies["cluster_id"] != -1].iloc[0]

print("\n===== FILM DANS UN CLUSTER =====")
print("Film choisi :", clustered_movie["title"])
print("Cluster :", clustered_movie["cluster_id"])

recommendations = recommend_movies(
    clustered_movie["movie_id"],
    movies,
    scaled_features
)

print("\nRecommandations :")
print(
    recommendations[
        ["title", "genres", "average_rating", "recommendation_type"]
    ].to_string(index=False)
)

# 5. Choisir un film considéré comme bruit
noise_movie = movies[movies["cluster_id"] == -1].iloc[0]

print("\n===== FILM BRUIT =====")
print("Film choisi :", noise_movie["title"])
print("Cluster :", noise_movie["cluster_id"])

recommendations = recommend_movies(
    noise_movie["movie_id"],
    movies,
    scaled_features
)

print("\nRecommandations :")
print(
    recommendations[
        ["title", "genres", "average_rating", "similarity", "recommendation_type"]
    ].to_string(index=False)
)
