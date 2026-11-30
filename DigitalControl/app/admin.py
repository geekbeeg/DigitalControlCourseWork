from django.contrib import admin
from .models import ProcessingSettings, VideoSource
# Register your models here.

@admin.register(VideoSource)
class VideoSourceAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "name",
        "source_type",
        "created_at",
    )

    list_filter = ("source_type",)
    search_fields = ("name", "rtsp_url")

@admin.register(ProcessingSettings)
class ProcessingSettingsAdmin(admin.ModelAdmin):
    list_display = (
        "device",
        "confidence",
        "model_process",
        "save_fragments",
    )