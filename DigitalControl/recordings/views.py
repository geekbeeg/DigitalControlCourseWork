from pathlib import Path
from django.conf import settings
from django.shortcuts import render
from django.contrib.auth.decorators import login_required

# Create your views here.
@login_required
def recordings_page(request):
    recordings_dir = Path(settings.MEDIA_ROOT) / "violations"

    recordings = []

    if recordings_dir.exists():
        for file in recordings_dir.glob("*.mp4"):
            recordings.append({
                "name": file.name,
                "url": f"{settings.MEDIA_URL}violations/{file.name}",
                "created": file.stat().st_mtime,
            })

    recordings.sort(key=lambda item: item["created"], reverse=True)

    return render(request, "recordings/recordings.html", {"recordings": recordings},)