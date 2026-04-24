import cv2 as cv
import sys
import time

from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QLineEdit, QPushButton
from PyQt5.QtCore import QTimer, Qt, QThread
from PyQt5.QtGui import QImage, QPixmap

from face_detection import FaceDetector


class VideoThread(QThread):
    """
    Video thread class

    -----------------------------------
    Used to separate frame reading from 
    the camera into a separate thread
    -----------------------------------
    """

    def __init__(self, camera_url):
        super().__init__()
        self.camera_url = camera_url
        self.running = True
        self.frame = None

    def run(self):
        cap = cv.VideoCapture(self.camera_url)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1) # Reduce buffer to minimize latency

        while self.running:
            ret, frame = cap.read()
            if ret:
                self.frame = frame

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


class DetectionThread(QThread):
    """
    Detection thread class

    ----------------------------------------------------
    Used to separate detection and recognition processes 
    from the camera into a separate thread
    ----------------------------------------------------
    """

    def __init__(self, face_detector):
        super().__init__()
        self.face_detector = face_detector
        self.running = True

        self.input_frame = None
        self.output_frame = None

    def run(self):
        while self.running:
            if self.input_frame is None:
                time.sleep(0.005) # Small sleep to prevent CPU spinning when no frame available
                continue

            frame = self.input_frame.copy()

            self.face_detector.detection_process(frame)

            self.output_frame = frame

    def set_frame(self, frame):
        """
        Set frame method

        ------------------------------------------
        Provide a new frame for detection processing
        ------------------------------------------
        """
        self.input_frame = frame

    def stop(self):
        self.running = False
        self.wait()


class StartWindow(QMainWindow):
    """
    Start Window class

    ------------------------------------------
    The UI window for selecting a video device
    ------------------------------------------
    """
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Camera Source")
        self.setGeometry(300, 300, 400, 150)

        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Camera URL")

        self.camera_button = QPushButton("Connect")
        self.webcam_button = QPushButton("Webcam")

        self.camera_button.clicked.connect(self.connect_camera)
        self.webcam_button.clicked.connect(self.connect_webcam)

        layout = QVBoxLayout()
        layout.addWidget(self.url_input)
        layout.addWidget(self.camera_button)
        layout.addWidget(self.webcam_button)

        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    
    def connect_camera(self):
        url = "http://" + self.url_input.text().strip() + "/video" # Address of the IP Camera
        if not url:
            return
        
        self.start_camera(url)

    
    def connect_webcam(self):
        self.start_camera(0)


    def start_camera(self, source):
        self.camera_window = CameraWindow(source)
        self.camera_window.show()
        self.close()


class CameraWindow(QMainWindow):
    """
    Main Window class

    ------------------------------------
    Main UI window with the video stream
    ------------------------------------
    """

    def __init__(self, camera_url):
        super().__init__()

        self.camera_url = camera_url

        self.initCamera()
        self.initUI()


    def initCamera(self):
        temp_cap = cv.VideoCapture(self.camera_url)

        self.video_width = int(temp_cap.get(cv.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(temp_cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        fps = int(temp_cap.get(cv.CAP_PROP_FPS))

        temp_cap.release()

        self.face_detector = FaceDetector(self.video_width, self.video_height)
        
        self.video_thread = VideoThread(self.camera_url)
        self.video_thread.start()

        self.detection_thread = DetectionThread(self.face_detector)
        self.detection_thread.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(int(1000 / max(fps, 1)))


    def initUI(self):
        self.setWindowTitle("Camera Stream")
        self.setGeometry(100, 100, 1280, 720)

        screen = QApplication.primaryScreen().geometry()
        self.move(screen.center() - self.rect().center())

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setScaledContents(True)
        self.image_label.setMinimumSize(1280, 720)
        self.image_label.setStyleSheet("background-color: black;")

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)

        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)


    def update_frame(self):
        frame = self.video_thread.frame

        if frame is None:
            return

        self.detection_thread.set_frame(frame)

        detected = self.detection_thread.output_frame

        if detected is not None:
            self.display_video(detected)


    def resize_frame(self, frame, target_w):
        h, w = frame.shape[:2]

        aspect_ratio = target_w / float(w)

        target_h = int(h * aspect_ratio)

        return cv.resize(frame, (target_w, target_h), interpolation=cv.INTER_AREA)


    def display_video(self, frame):
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        frame_rgb = self.resize_frame(frame_rgb, 1280)

        h, w, ch = frame_rgb.shape
        bytes_per_line = w * ch

        qt_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        self.image_label.setPixmap(pixmap)


    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()


    def closeEvent(self, event):
        if hasattr(self, 'video_thread'):
            self.video_thread.stop()
        
        if hasattr(self, 'detection_thread'):
            self.detection_thread.stop()

        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    start = StartWindow()
    start.show()

    sys.exit(app.exec_())