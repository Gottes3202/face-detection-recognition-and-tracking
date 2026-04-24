import cv2
import math
from pathlib import Path
import os
import sys


def resource_path(relative_path):
    """
    Folder import function
    
    ---------------------------------------------------
    Gets the absolute path to a resource, 
    works for both development and PyInstaller packages
    ---------------------------------------------------
    """

    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath("")

    return os.path.join(base_path, relative_path)


class FaceDetector():
    """Face Detector class"""

    def __init__(self, frame_width: int, frame_height: int):
        """Face Detector initialization"""

        self.detector_model_path = resource_path("models/face_detection_yunet_2023mar.onnx") # Detection model
        recognizer_model_path = resource_path("models/face_recognition_sface_2021dec.onnx") # Recognition model

        # Main detector object creation
        self.detector = cv2.FaceDetectorYN.create(
            self.detector_model_path, "",
            (frame_width, frame_height),
            score_threshold = 0.8, 
            nms_threshold = 0.3,
            top_k = 50,
            backend_id = 0,
            target_id = 0
        )

        # Main recognizer object creation
        self.recognizer = cv2.FaceRecognizerSF.create(
            recognizer_model_path, "",
            backend_id = 0,
            target_id = 0
        )

        self.get_reference_faces(resource_path("face_photos"), frame_width, frame_height)
        
        self.faces_state = [] # List of face attributes
        self.max_missed = 10 # Frames before removing lost face from the list of face attributes

        self.frame_counter = 0 # Frame counter for basic program needs
        self.recognition_interval = 50 # Number of frames between recognitions

    
    def get_reference_faces(self, reference_folder, frame_width, frame_height):
        """Method for obtaining reference faces from a face database"""

        # Creation of the detector object for detecting faces in reference photos
        self.ref_detector = cv2.FaceDetectorYN.create(
            self.detector_model_path, "",
            (frame_width, frame_height),
            score_threshold = 0.8, 
            nms_threshold = 0.3,
            top_k = 50,
            backend_id = 0,
            target_id = 0
        )
        
        folder = Path(reference_folder)

        self.reference_dict = {} # Dictionary with face features for reference

        for file in folder.iterdir():
            if file.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                image = cv2.imread(file, cv2.IMREAD_COLOR_RGB)
                image = cv2.resize(image, (960, 1280), interpolation=cv2.INTER_AREA)
                self.ref_detector.setInputSize((image.shape[1], image.shape[0]))
                _, face_img = self.ref_detector.detect(image)
                aligned_img = self.recognizer.alignCrop(image, face_img[0])
                reference_feature = self.recognizer.feature(aligned_img)
                
                self.reference_dict[file.stem.upper()] = reference_feature

        
    def detect_faces(self, frame):
        """Face detection method"""

        status, faces = self.detector.detect(frame)

        for f in self.faces_state:
            f["missed"] += 1

        if not status or faces is None:
            return
        
        for face in faces:
            x, y, w, h = face[:4]

            matched = self.match_face(x, y, w, h)

            if matched:
                matched["bbox"] = self.smooth_bbox(matched["bbox"], (x, y, w, h))
                matched["missed"] = 0
                matched["face"] = face

            else:
                self.faces_state.append({
                    "bbox": (x, y, w, h),
                    "face": face,
                    "identity": "UNKNOWN",
                    "color": (0, 0, 255),
                    "missed": 0,
                    "last_recognition_frame": -50
                })


    def smooth_bbox(self, prev, curr, alpha=0.6):
        """
        Bbox smoothing method

        -------------------------------------------
        Used to smooth out the movement of the bbox
        -------------------------------------------
        """

        px, py, pw, ph = prev # Previous coordinates of the bbox
        cx, cy, cw, ch = curr # Current coordinates of the bbox

        return(
            alpha * cx + (1 - alpha) * px,
            alpha * cy + (1 - alpha) * py,
            alpha * cw + (1 - alpha) * pw,
            alpha * ch + (1 - alpha) * ph
        )
        

    def match_face(self, x, y, w, h):
        """
        Face matching method

        -----------------------------------------------------
        Used to track the movement of a face so that the same 
        face is not identified as a new face after moving
        -----------------------------------------------------
        """

        best_face = None
        best_dist = float('inf')

        cx = x + w / 2 # X-coordinate of the cetner of the face
        cy = y + h / 2 # Y-coordinate of the center of the face

        for f in self.faces_state:
            fx, fy, fw, fh = f["bbox"]

            fcx = fx + fw / 2
            fcy = fy + fh / 2

            dist = math.hypot(cx - fcx, cy - fcy)

            if dist < best_dist:
                best_dist = dist
                best_face = f

        if best_dist < 50: # Max pixel distance to consider it the same face
            return best_face
        
        return None


    def cleanup_faces(self):
        """Method for removing unused faces from the list of faces"""

        self.faces_state = [
            f for f in self.faces_state
            if f["missed"] < self.max_missed
            ]


    def recognize_faces(self, frame):
        """Face recognition method"""

        for f in self.faces_state:
            frame_since_recognition = self.frame_counter - f["last_recognition_frame"] # Frame counter since the last regognition

            if frame_since_recognition < self.recognition_interval:
                continue
            
            aligned = self.recognizer.alignCrop(frame, f["face"])
            feature = self.recognizer.feature(aligned)

            scores = []

            for ref_name, ref_feature in self.reference_dict.items():
                score = self.recognizer.match(feature, ref_feature, cv2.FaceRecognizerSF_FR_COSINE)
                scores.append((score, ref_name))

            max_score, name = max(scores, key=lambda x: x[0])

            if max_score >= 0.35: # Cosine similarity threshold for positive identification
                f["identity"] = f"{name} ({max_score:.2f})"
                f["color"] = (255, 0, 0)

            f["last_recognition_frame"] = self.frame_counter


    def draw_rectangle(self, frame):
        """Bbox and identity label visualization method"""

        for f in self.faces_state:
            x, y, w, h = map(int, f['bbox'])

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                f['color'],
                1
            )
                
            cv2.putText(
                frame,
                f['identity'],
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                f['color'],
                1
            )


    def detection_process(self, frame):
        """Main method of the Face Detector"""

        self.detect_faces(frame)

        self.cleanup_faces()

        if self.frame_counter % self.recognition_interval == 0:
            self.recognize_faces(frame)

        self.draw_rectangle(frame)

        self.frame_counter +=1