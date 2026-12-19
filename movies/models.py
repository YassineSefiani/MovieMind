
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


class UserProfile(models.Model):
    user_id = models.IntegerField(unique=True)
    age = models.IntegerField()
    gender = models.CharField(max_length=1)
    occupation = models.CharField(max_length=50)
    zipcode = models.CharField(max_length=20)

    def __str__(self):
        return f"User {self.user_id}"


class Rating(models.Model):
    user = models.ForeignKey(
        UserProfile,
        on_delete=models.CASCADE,
        related_name="ratings"
    )

    movie = models.ForeignKey(
        Movie,
        on_delete=models.CASCADE,
        related_name="ratings"
    )

    rating = models.IntegerField()
    timestamp = models.IntegerField()

    class Meta:
        unique_together = ("user", "movie")

    def __str__(self):
        return f"{self.user} - {self.movie} : {self.rating}"
