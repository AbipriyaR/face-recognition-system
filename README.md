# Real-Time Face Recognition System

A real-time face recognition system built using a pre-trained FaceNet model and OpenCV.
The system detects faces from a live webcam feed and recognizes known individuals trained from a custom dataset.

## Features
- Real-time face detection using MediaPipe
- Face recognition using FaceNet embeddings
- Supports multiple individuals (7+ classes)
- Unknown face detection
- Webcam-based live recognition
- Clean and modular Python code

## Tech Stack
- Python 3.10
- OpenCV
- MediaPipe
- TensorFlow
- Keras FaceNet
- Scikit-learn
- NumPy


*(Dataset not included for privacy reasons)*

## How to Run

pip install -r requirements.txt
python train.py
python face_recognition_webcam.py
