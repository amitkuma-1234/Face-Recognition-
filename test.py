import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FaceCNN


# ==========================================
# Device Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# Test Dataset Path
# ==========================================
test_path = "dataset/test"


# ==========================================
# Image Transform
# ==========================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# ==========================================
# Load Test Dataset
# ==========================================
test_dataset = datasets.ImageFolder(
    root=test_path,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


# ==========================================
# Total Classes
# ==========================================
num_classes = len(test_dataset.classes)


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
# Testing
# ==========================================
correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward Pass
        outputs = model(images)

        # Predicted Class
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()


# ==========================================
# Test Accuracy
# ==========================================
accuracy = 100 * correct / total

print("\n========== Test Result ==========")
print(f"Total Images   : {total}")
print(f"Correct Images : {correct}")
print(f"Test Accuracy  : {accuracy:.2f}%")