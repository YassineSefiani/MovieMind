from django.db import models


class Movie(models.Model):
    movie_id = models.IntegerField(unique=True)
    title = models.CharField(max_length=255)
    poster_url = models.URLField(max_length=500, blank=True, default="")
    release_year = models.IntegerField(null=True, blank=True)

    genres = models.CharField(max_length=500, blank=True)

    average_rating = models.FloatField(default=0.0)
    rating_count = models.IntegerField(default=0)

    cluster_id = models.IntegerField(null=True, blank=True)

    def __str__(self):
        return self.title