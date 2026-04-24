

<h3 align="center">Face Detection, Recognition and Tracking App</h3>

<div align="center">


</div>

---

<p align="center"> A real-time face detection, recognition and tracking desktop application built with OpenCV and PyQt5. Supports IP cameras and webcams.
    <br> 
</p>

## 📝 Table of Contents

- [About](#about)
- [Getting Started](#getting_started)
- [Usage](#usage)
- [Authors](#authors)
- [References](#references)
- [Licence](#license)

## 🧐 About <a name = "about"></a>

- **IP camera** via URL or **webcam** support
- Real-time **face detection** (OpenCV YuNet)
- **Face recognition** against a reference photo database (OpenCV SFace)
- **Smoothed bounding box** tracking between frames
- PyQt5 graphical user interface
- Automatic cleanup of lost faces

## 🏁 Getting Started <a name = "getting_started"></a>

These instructions will get you a copy of the project up and running on your local machine for development and testing purposes. See [deployment](#deployment) for notes on how to deploy the project on a live system.

 ***Prerequisites***

- Python 3.8 or higher
- pip

 ***Installing***

1. **Clone the repository**

    ```bash
   git clone https://github.com/Gottes3202/face-detection-recognition-and-tracking.git
   cd face_detector_app

2. **Install dependencies**

    ```bash
    pip install -r requirements.txt

3. **Add reference photos**

    Place reference face photos into face_photos/ folder.
    One photo per person is sufficient; use a clear, front-facing image.
    The filename (without extension) is used as the person's identity.

    Supported formats: .jpg, .jpeg, .png

4. **Running the App**

    ```bash
    python main.py    

5. **Stopping the App**

    To stop the application, press "Esc"

## 🎈 Usage <a name="usage"></a>

- The application displays bounding boxes around detected faces
- **Green box** = recognized person (name shown)
- **Red box** = unknown person
- Press **Esc** to close the video window

## ✍️ Authors <a name = "authors"></a>

- @Gottes3202(https://github.com/Gottes3202) - Idea & Development

## References <a name="references"></a>

These models are part of OpenCV Zoo and are distributed under the MIT License.

| File | Source |
|------|--------|
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo - YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo - SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |

Copyright © OpenCV. Distributed under MIT License.

## 📝 License <a name = "license"></a>

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

ONNX models in the `models/` folder are part of [OpenCV Zoo](https://github.com/opencv/opencv_zoo) 
and are distributed under the MIT License. Copyright © OpenCV.