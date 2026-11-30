from .config import *

class Box:
    def __init__(self, id, cls, prob, coords, boxWH, clsName):
        self.id: int = id
        self.cls: int = cls
        self.prob: float = prob
        self.xStart: int = coords[0]
        self.yStart: int = coords[1]
        self.xEnd: int = coords[2]
        self.yEnd: int = coords[3]
        self.centerX: int = boxWH[0]
        self.centerY: int = boxWH[1]
        self.width: int = boxWH[2]
        self.height: int = boxWH[3]
        self.clsName: str = clsName
        self.color: tuple = COLOR_WHITE

class Person(Box):
    def __init__(self, id, cls, prob, coords, boxWH, clsName):
        super().__init__(id, cls, prob, coords, boxWH, clsName)
        self.detections: list = []
        # self.nose: list[int] =  []
        # self.lEye: list[int] =  []
        # self.rEye: list[int] =  []
        # self.lEar: list[int] =  []
        # self.rEar: list[int] =  []
        # self.lShoulder: list[int] = []
        # self.rShoulder: list[int] = []
        # self.lElbow: list[int] = [] 
        # self.rElbow: list[int] = [] 
        # self.lWrist: list[int] = [] 
        # self.rWrist: list[int] = [] 
        # self.lHip: list[int] =  []
        # self.rHip: list[int] =  []
        # self.lKnee: list[int] = [] 
        # self.rKnee: list[int] = [] 
        # self.lAnkle: list[int] = [] 
        # self.rAnkle: list[int] = [] 
        self._fields = ['nose', 'lEye', 'rEye', 'lEar', 'rEar', 'lShoulder', 
                        'rShoulder', 'lElbow', 'rElbow', 'lWrist', 'rWrist',
                          'lHip', 'rHip', 'lKnee', 'rKnee', 'lAnkle', 'rAnkle']
        for field in self._fields:
            setattr(self, field, [])

    def __iter__(self):
        yield self.nose
        yield self.lEye
        yield self.rEye
        yield self.lEar
        yield self.rEar
        yield self.lShoulder
        yield self.rShoulder
        yield self.lElbow
        yield self.rElbow
        yield self.lWrist
        yield self.rWrist
        yield self.lHip
        yield self.rHip
        yield self.lKnee
        yield self.rKnee
        yield self.lAnkle
        yield self.rAnkle

    def __getitem__(self, item):
        if isinstance(item, int):
            field_name = self._fields[item]
            return getattr(self, field_name)

# class Pose():
#     def __init__(self, id, boxCoords, vertexCoords):
#         self.id: int = id
#         self.xStart: int = boxCoords[0]
#         self.xEnd: int = boxCoords[1]
#         self.yStart: int = boxCoords[2]
#         self.yEnd: int = boxCoords[3]
#         self.nose: int = vertexCoords[0]
#         self.lEye: int = vertexCoords[1]
#         self.rEye: int = vertexCoords[2]
#         self.lEar: int = vertexCoords[3]
#         self.rEar: int = vertexCoords[4]
#         self.lShoulder: int = vertexCoords[5]
#         self.rShoulder: int = vertexCoords[6]
#         self.lWrist: int = vertexCoords[9]
#         self.rWrist: int = vertexCoords[10]
#         self.lHip: int = vertexCoords[11]
#         self.rHip: int = vertexCoords[12]
#         self.lKnee: int = vertexCoords[13]
#         self.rKnee: int = vertexCoords[14]
#         self.lAnkle: int = vertexCoords[15]
#         self.rAnkle: int = vertexCoords[16]

from collections import deque
from datetime import datetime
from pathlib import Path
import time
import threading
import cv2
import subprocess

class FragmentRecorder:
    def __init__(self, output_dir, fps, frame_size):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.fps = fps if fps and fps > 0 else 25.0
        self.frame_size = frame_size

        self.before_seconds = 5
        self.after_seconds = 5
        self.confirm_seconds = 3

        self.buffer = deque()
        self.red_since = None
        self.triggered = False
        self.recording_until = None
        self.clip_frames = []
        self.clip_start_time = None
        self.writer_threads = []

    def update(self, frame, is_red, timestamp=None):
        now = time.monotonic() if timestamp is None else timestamp

        self.buffer.append((now, frame.copy()))

        while self.buffer and now - self.buffer[0][0] > self.before_seconds:
            self.buffer.popleft()

        if is_red:
            if self.red_since is None:
                self.red_since = now
                self.triggered = False
        else:
            self.red_since = None
            self.triggered = False

        if (
            is_red
            and not self.triggered
            and self.recording_until is None
            and now - self.red_since >= self.confirm_seconds
        ):
            self.triggered = True

            start_time = self.red_since - self.before_seconds
            self.recording_until = self.red_since + self.after_seconds

            self.clip_frames = [
                image for t, image in self.buffer
                if t >= start_time
            ]
            self.clip_start_time = self.buffer[0][0]
        elif self.recording_until is not None:
            self.clip_frames.append(frame.copy())

        if (
            self.recording_until is not None
            and now >= self.recording_until
        ):
            frames = self.clip_frames
            duration = now - self.clip_start_time
            record_fps = len(frames) / duration if duration > 0 else self.fps
            self.clip_frames = []
            self.recording_until = None

            thread = threading.Thread(
                target=self._write_video,
                args=(frames, record_fps),
                daemon=False,
            )
            thread.start()
            self.writer_threads.append(thread)

    def _write_video(self, frames, record_fps):
        if not frames:
            return

        filename = f"violation_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        path = self.output_dir / filename

        height, width = frames[0].shape[:2]

        command = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}",
            "-framerate", str(record_fps),
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(path),
        ]

        print(f"Начало записи: {filename}")

        process = None

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            for frame in frames:
                if frame.shape[:2] != (height, width):
                    raise ValueError(
                        "Размеры кадров в фрагменте различаются"
                    )

                process.stdin.write(frame.tobytes())

            process.stdin.close()
            process.stdin = None

            _, errors = process.communicate()

            if process.returncode == 0:
                print(f"Видео сохранено: {path}")
            else:
                print("Ошибка FFmpeg:")
                print(errors.decode("utf-8", errors="replace"))

        except (OSError, ValueError) as error:
            print(f"Ошибка записи: {error}")

            if process is not None:
                if process.stdin is not None:
                    process.stdin.close()
                if process.poll() is None:
                    process.kill()
                process.wait()

    def finish(self):
        for thread in self.writer_threads:
            thread.join()