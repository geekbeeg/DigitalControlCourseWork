import cv2
from ultralytics import YOLO
from .config import *
from .classes import *
from .functions import *
import threading
from django.conf import settings

class VideoProcessor:
    def __init__(self):
        self.thread = None
        self.stop_event = threading.Event()
        self.current_frame = None
        self.lock = threading.Lock()
        self.frame_id = 0
        self.video_path = None
        self.device = "0"
        self.confidence = 0.5
        self.model_process = True
        self.save_fragments = True
        self.detectObject = YOLO(MODEL_OBJECT_DETECT)
        self.detectPose = YOLO(MODEL_POSE)

    @property
    def is_running(self):
        return self.thread is not None and self.thread.is_alive()
    
    def get_frame(self):
        with self.lock:
            if self.current_frame is not None:
                return self.frame_id, self.current_frame.copy()
            return 0, None
        
    def main(self):
        capture = cv2.VideoCapture(self.video_path)
        if capture == None: 
            return -1
        
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        # fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        recorder: FragmentRecorder = None

        if self.save_fragments and self.model_process:
            recorder = FragmentRecorder(output_dir=settings.MEDIA_ROOT / "violations",
                fps=fps,
                frame_size=(width, height),
            )

        detectObject = self.detectObject
        detectPose = self.detectPose
        # detectFire = YOLO(MODEL_FIRE_DETECT)
        persons: list = None
        equipment: list = None

        frameCounter = 0
        
        while not self.stop_event.is_set():
            ret, frame = capture.read()
            if not ret: break

            if self.model_process:
                frameCounter += 1
                if frameCounter % PRODUCE_EVERY_FRAME == 0:
                    persons, equipment = predictObject(detectObject, frame, self.device, self.confidence)
                    predictPose(detectPose, frame, persons, self.device, self.confidence)
                    setPersonColor(equipment, persons)
                if frameCounter > PRODUCE_EVERY_FRAME * 1000:
                    frameCounter = 0

                if persons and equipment:
                    drawBoxes(equipment, persons, frame)

            # frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

            # isViolation = any(person.color == COLOR_RED for person in persons)
            isViolation = any(person.color == COLOR_RED for person in (persons or []))

            if recorder:
                recorder.update(frame=frame, is_red=isViolation, )
            
            with self.lock:
                self.current_frame = frame
                self.frame_id += 1

            # cv2.imshow('windows', frame)

            # key = cv2.waitKey(1) & 0xFF
            # if key == ord('q'):
            #     break
            # elif key == ord(' '):
            #     cv2.waitKey(0)
            # elif key == ord('d'):
            #     current_frame = capture.get(cv2.CAP_PROP_POS_FRAMES)
            #     capture.set(cv2.CAP_PROP_POS_FRAMES, current_frame + (10 * fps))
            # elif key == ord('a'):
            #     current_frame = capture.get(cv2.CAP_PROP_POS_FRAMES)
            #     capture.set(cv2.CAP_PROP_POS_FRAMES, current_frame - (5 * fps))
        
        with self.lock:
            self.current_frame = None

        if recorder:
            recorder.finish()

        capture.release()
        return 0

    def start(self, video_path, device="0",confidence=0.5,model_process=True,save_fragments=True,):
        if self.is_running:
            return False

        if not video_path:
            return False

        self.video_path = video_path
        self.device = device
        self.confidence = confidence
        self.model_process = model_process
        self.save_fragments = save_fragments
        self.video_path = video_path
        self.stop_event.clear()

        with self.lock:
            self.current_frame = None
            self.frame_id = 0

        self.thread = threading.Thread(
            target=self.main,
            daemon=True
        )
        self.thread.start()

        return True

    def stop(self):
        if self.thread and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join()

processor = VideoProcessor()