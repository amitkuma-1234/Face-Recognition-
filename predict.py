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
# Total Classes
# ==========================================
num_classes = len(embeddings)


# ==========================================
# Load Trained Model
# ==========================================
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
# Image Path
# ==========================================
image_path = input("Enter Image Path : ")


# ==========================================
# Load Image
# ==========================================
image = Image.open(image_path).convert("RGB")

image = transform(image)

image = image.unsqueeze(0)

image = image.to(device)


# ==========================================
# Generate Embedding
# ==========================================
with torch.no_grad():
    test_embedding = model.get_embedding(image)

test_embedding = test_embedding.cpu().numpy()


# ==========================================
# Find Best Match
# ==========================================
best_person = ""
best_distance = float("inf")


for person, person_embeddings in embeddings.items():

    for embedding in person_embeddings:

        # Euclidean Distance
        distance = np.linalg.norm(test_embedding - embedding)

        if distance < best_distance:
            best_distance = distance
            best_person = person


# ==========================================
# Result
# ==========================================
print("\n========== Prediction ==========")
print("Recognized Person :", best_person)
print("Distance :", best_distance)