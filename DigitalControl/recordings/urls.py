from django.urls import path
from . import views

urlpatterns = [
    path("", views.recordings_page, name="recordings"),
]