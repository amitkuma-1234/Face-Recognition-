import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FaceCNN


# ==========================================
# Device Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using Device : {device}")


# ==========================================
# Dataset Path
# ==========================================
train_path = "dataset/train"
val_path = "dataset/val"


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
train_dataset = datasets.ImageFolder(
    root=train_path,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    root=val_path,
    transform=transform
)


# ==========================================
# Data Loader
# ==========================================
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# ==========================================
# Total Classes
# ==========================================
num_classes = len(train_dataset.classes)

print("Classes :", train_dataset.classes)
print("Total Classes :", num_classes)


# ==========================================
# Load Model
# ==========================================
model = FaceCNN(num_classes=num_classes)
model = model.to(device)


# ==========================================
# Loss Function
# ==========================================
criterion = nn.CrossEntropyLoss()


# ==========================================
# Optimizer
# ==========================================
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==========================================
# Training Settings
# ==========================================
epochs = 10


# ==========================================
# Training Loop
# ==========================================
for epoch in range(epochs):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Previous gradients remove
        optimizer.zero_grad()

        # Forward Pass
        outputs = model(images)

        # Calculate Loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update Weights
        optimizer.step()

        running_loss += loss.item()

        # Prediction
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss : {running_loss:.4f} "
        f"Train Accuracy : {train_accuracy:.2f}%"
    )


# ==========================================
# Validation
# ==========================================
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

val_accuracy = 100 * correct / total

print(f"\nValidation Accuracy : {val_accuracy:.2f}%")


# ==========================================
# Save Model
# ==========================================
torch.save(model.state_dict(), "face_model.pth")

print("\nModel Saved Successfully!")