
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


def apply_dbscan(scaled_features, eps=1.5, min_samples=10):
    """
    Applique DBSCAN sur les caractéristiques normalisées.

    Paramètres :
        scaled_features : matrice numérique normalisée
        eps : distance maximale entre deux voisins
        min_samples : nombre minimum de points pour former une zone dense

    Retourne :
        labels : cluster attribué à chaque film
        results : statistiques du clustering
    """

    # Création du modèle DBSCAN
    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="euclidean"
    )

    # Entraînement et prédiction des clusters
    labels = model.fit_predict(scaled_features)

    # Identification des clusters et du bruit
    unique_labels = set(labels)

    n_clusters = len(unique_labels - {-1})
    n_noise = int(np.sum(labels == -1))

    # Calcul du score silhouette sans les points bruit
    non_noise_mask = labels != -1
    non_noise_labels = labels[non_noise_mask]

    score = None

    if (
        len(non_noise_labels) > 1
        and len(set(non_noise_labels)) >= 2
        and len(set(non_noise_labels)) < len(non_noise_labels)
    ):
        score = silhouette_score(
            scaled_features[non_noise_mask],
            non_noise_labels
        )

    results = {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_percentage": round(
            (n_noise / len(labels)) * 100, 2
        ),
        "silhouette_score": score,
        "eps": eps,
        "min_samples": min_samples
    }

    return labels, results
