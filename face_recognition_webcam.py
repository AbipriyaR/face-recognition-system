import cv2
import pickle
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet

# Load model
with open("model.pkl", "rb") as f:
    model, encoder = pickle.load(f)

detector = MTCNN()
embedder = FaceNet()

cap = cv2.VideoCapture(0)

THRESHOLD = 0.6  # Confidence threshold

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    for face_data in faces:
        x, y, w, h = face_data['box']
        face = rgb[y:y+h, x:x+w]

        if face.size == 0:
            continue

        face = cv2.resize(face, (160, 160))
        embedding = embedder.embeddings([face])[0]

        probs = model.predict_proba([embedding])[0]
        best_idx = np.argmax(probs)
        confidence = probs[best_idx]

        if confidence > THRESHOLD:
            name = encoder.inverse_transform([best_idx])[0]
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"{name} ({confidence:.2f})",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
