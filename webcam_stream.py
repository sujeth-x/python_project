import cv2
import threading

class WebcamStream:
    def __init__(self, src=1):  # Change to your IRuin index if needed
        self.src = src
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)

        # Force MJPG for IRuin webcam (no corruption)
        self.stream.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.stream.set(cv2.CAP_PROP_FPS, 30)
        self.stream.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)

        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

        # Start background thread
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            if not self.stream.isOpened():
                self.stop()
            else:
                (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()
