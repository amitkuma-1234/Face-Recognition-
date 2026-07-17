import cv2
import pickle
import numpy as np
from PIL import Image

import torch
from torchvision import transforms

from model import FaceCNN


# ==========================================
# Device Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# Load Embeddings
# ==========================================
with open("embeddings.pkl", "rb") as file:
    embeddings = pickle.load(file)


# ==========================================
# Load Model
# ==========================================
num_classes = len(embeddings)

model = FaceCNN(num_classes)

model.load_state_dict(
    torch.load("face_model.pth", map_location=device)
)

model.to(device)
model.eval()


# ==========================================
# Image Transform
# ==========================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# ==========================================
# Load Face Detector
# ==========================================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# ==========================================
# Open Webcam
# ==========================================
camera = cv2.VideoCapture(0)


print("Press Q to Exit")


# ==========================================
# Webcam Loop
# ==========================================
while True:

    success, frame = camera.read()

    if not success:
        break

    # Convert to Gray Image
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect Faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # Loop Through Faces
    for (x, y, w, h) in faces:

        # Crop Face
        face = frame[y:y+h, x:x+w]

        # Convert BGR -> RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Convert OpenCV Image to PIL Image
        face = Image.fromarray(face)

        # Transform Image
        face = transform(face)

        face = face.unsqueeze(0)

        face = face.to(device)

        # Generate Embedding
        with torch.no_grad():
            test_embedding = model.get_embedding(face)

        test_embedding = test_embedding.cpu().numpy()

        # Find Best Match
        best_person = "Unknown"
        best_distance = float("inf")

        for person, person_embeddings in embeddings.items():

            for embedding in person_embeddings:

                distance = np.linalg.norm(
                    test_embedding - embedding
                )

                if distance < best_distance:
                    best_distance = distance
                    best_person = person

        # Recognition Threshold
        threshold = 1.0

        if best_distance > threshold:
            best_person = "Unknown"

        # Draw Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Show Name
        cv2.putText(
            frame,
            best_person,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Display Frame
    cv2.imshow("Face Recognition", frame)

    # Exit on Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# Close Webcam
# ==========================================
camera.release()

cv2.destroyAllWindows()