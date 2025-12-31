import os
import cv2
import numpy as np
import pickle

from mtcnn import MTCNN
from keras_facenet import FaceNet
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

DATASET_PATH = "dataset"

detector = MTCNN()
embedder = FaceNet()

X = []
y = []

for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(rgb)

        if len(faces) == 0:
            continue

        x, y1, w, h = faces[0]['box']
        face = rgb[y1:y1+h, x:x+w]
        face = cv2.resize(face, (160, 160))

        embedding = embedder.embeddings([face])[0]

        X.append(embedding)
        y.append(person_name)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Train classifier
model = SVC(kernel='linear', probability=True)
model.fit(X, y_encoded)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump((model, encoder), f)

print("✅ Training complete. Model saved as model.pkl")
