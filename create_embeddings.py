import os
import pickle
import torch
from torchvision import datasets, transforms
from PIL import Image

from model import FaceCNN


# ==========================================
# Device Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# Dataset Path
# ==========================================
dataset_path = "dataset/train"


# ==========================================
# Image Transform
# ==========================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# ==========================================
# Load Dataset
# ==========================================
dataset = datasets.ImageFolder(dataset_path)

class_names = dataset.classes
num_classes = len(class_names)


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
# Dictionary to Store Embeddings
# ==========================================
embeddings = {}


# ==========================================
# Generate Embeddings
# ==========================================
for person in class_names:

    person_folder = os.path.join(dataset_path, person)

    embeddings[person] = []

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = Image.open(image_path).convert("RGB")

        image = transform(image)

        image = image.unsqueeze(0)

        image = image.to(device)

        with torch.no_grad():

            embedding = model.get_embedding(image)

        embedding = embedding.cpu().numpy()

        embeddings[person].append(embedding)


# ==========================================
# Save Embeddings
# ==========================================
with open("embeddings.pkl", "wb") as file:

    pickle.dump(embeddings, file)


print("Embeddings Saved Successfully!")