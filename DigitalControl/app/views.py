from django.shortcuts import render
from django.contrib import messages
from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from .engine.main import processor
from .engine import config
import time
import cv2
from .models import VideoSource, ProcessingSettings
from django.shortcuts import get_object_or_404
from django.core.exceptions import ValidationError
from django.contrib.auth.decorators import login_required
# Create your views here.

@login_required
def showPage(request):
    sources = VideoSource.objects.all().order_by("name")
    settings_obj, created = ProcessingSettings.objects.get_or_create(pk=1)
    context = {
        "sources": sources,
        "src": "",
        "device": settings_obj.device,
        "conf": settings_obj.confidence,
        "modelProcess": settings_obj.model_process,
        "saveFragments": settings_obj.save_fragments,
    }

    if request.method == "POST":
        if "saveSource" in request.POST:
            src = request.POST.get("src", "").strip()
            uploaded_file = request.FILES.get("video_file")

            if uploaded_file:
                source = VideoSource.objects.create(
                    name=uploaded_file.name,
                    source_type=VideoSource.SourceType.FILE,
                    video_file=uploaded_file,
                )

            elif src:
                if not src.lower().startswith(("rtsp://", "rtsps://")):
                    return JsonResponse(
                        {"error": "Введите RTSP-адрес или выберите видеофайл"},
                        status=400,
                    )

                source = VideoSource.objects.create(
                    name=f"Камера {VideoSource.objects.count() + 1}",
                    source_type=VideoSource.SourceType.RTSP,
                    rtsp_url=src,
                )

            else:
                return JsonResponse(
                    {"error": "Укажите RTSP-адрес или выберите видеофайл"},
                    status=400,
                )

            return JsonResponse({
                "status": "saved",
                "source_id": source.id,
                "source_name": source.name,
                "source_type": source.source_type,
                "source_url": source.rtsp_url,
            })

        if "stop" in request.POST:
            processor.stop()
            return JsonResponse({"status": "stopped"})

        if "run" in request.POST:
            settings_obj.device = request.POST.get("device", "cpu")
            try:
                settings_obj.confidence = float(request.POST.get("conf", "0.5"))
            except (ValueError, TypeError):
                return JsonResponse(
                    {"error": "Некорректный порог уверенности"},
                    status=400,
                )
            settings_obj.model_process = "modelProcess" in request.POST
            settings_obj.save_fragments = "saveFragments" in request.POST
            try:
                settings_obj.full_clean()
            except ValidationError as exc:
                return JsonResponse(
                    {"error": str(exc)},
                    status=400,
                )
            settings_obj.save()

            source_id = request.POST.get("source_id")
            src = ""
            if source_id:
                try:
                    source = VideoSource.objects.get(pk=source_id)
                except (VideoSource.DoesNotExist, ValueError):
                    return JsonResponse(
                        {"error": "Источник не найден"},
                        status=400,
                    )
                if source.source_type == VideoSource.SourceType.RTSP:
                    src = source.rtsp_url.strip()
                elif source.source_type == VideoSource.SourceType.FILE:
                    if source.video_file:
                        src = source.video_file.path
            else:
                src = request.POST.get("src", "").strip()
            if not src:
                return JsonResponse(
                    {"error": "Выберите источник видео"},
                    status=400,
                )
            processor.start( 
                video_path=src,
                device=settings_obj.device,
                confidence=settings_obj.confidence,
                model_process=settings_obj.model_process,
                save_fragments=settings_obj.save_fragments,
            )

            return JsonResponse({"status": "started"})

    return render(request, "app/gui.html", context)

def gen_frames():
    last_sent_id = -1
    wait_start = time.time()
    while not processor.is_running and (time.time() - wait_start < 5.0):
        time.sleep(0.1)

    while processor.is_running:
        frame_id, frame = processor.get_frame() 
        
        if frame is None or frame_id == last_sent_id:
            time.sleep(0.005)
            continue

        last_sent_id = frame_id

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # time.sleep(0.03)

def video_feed(request):
    return StreamingHttpResponse(
        gen_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )
