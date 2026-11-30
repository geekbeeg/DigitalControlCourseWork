from django.db import models
from django.core.validators import MinValueValidator, MaxValueValidator
# Create your models here.

class VideoSource(models.Model):

    class SourceType(models.TextChoices):
        RTSP = "rtsp", "RTSP-камера"
        FILE = "file", "Видеофайл"

    name = models.CharField(max_length=100,verbose_name="Название источника")
    source_type = models.CharField(max_length=10,choices=SourceType.choices,verbose_name="Тип источника")
    rtsp_url = models.CharField(max_length=500,blank=True,verbose_name="RTSP-адрес")
    video_file = models.FileField(upload_to="uploadVideos/",blank=True,verbose_name="Видеофайл")
    created_at = models.DateTimeField(auto_now_add=True,verbose_name="Дата добавления")

    def __str__(self):
        return self.name
    

class ProcessingSettings(models.Model):
    DEVICE_CHOICES = [
        ("0", "GPU"),
        ("cpu", "CPU"),
    ]

    device = models.CharField(max_length=3,choices=DEVICE_CHOICES,default="0",verbose_name="Устройство",)
    confidence = models.FloatField(default=0.5,validators=[MinValueValidator(0.0),MaxValueValidator(1.0),],verbose_name="Порог уверенности",)
    model_process = models.BooleanField(default=True,verbose_name="Обрабатывать нейросетью",)
    save_fragments = models.BooleanField(default=True,verbose_name="Сохранять фрагменты",)

    def __str__(self):
        return "Настройки обработки"